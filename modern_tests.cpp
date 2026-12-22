#define main hlrc_program
#include "HLRC.cpp"
#undef main
#include <cassert>
using namespace modern;
void near(const V &a, const V &b, float eps = 2e-6f) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i)
        assert(std::abs(a[i] - b[i]) < eps);
}
// Compare fused iterations with the original primitive-by-primitive tape.
void check_solver(int dim, float tolerance) {
    Config cfg;
    cfg.d = dim;
    cfg.tol = tolerance;
    std::mt19937 seed(91), copy = seed;
    Model ref(cfg, seed), fast(cfg, copy);
    auto run = [&](Model &m, bool fused) {
        int bias = m.row(m.p[4], 0, dim);
        IDs inputs, outputs;
        for (int i = 0; i < 33; ++i)
            inputs.push_back(m.row(m.p[0], i, dim));
        if (fused) {
            outputs = m.solve_block(inputs, bias);
        } else {
            for (int a : inputs) {
                int z = a;
                for (int i = 1; i <= cfg.hi; ++i) {
                    int v = m.act(m.add(m.add(m.linear(m.p[2], z), a), bias));
                    int next = m.add(z, v, .65f, .35f);
                    V delta = m.x(next);
                    for (int j = 0; j < dim; ++j)
                        delta[j] -= m.x(z)[j];
                    ++m.iterations;
                    bool done = i >= cfg.lo && norm(delta) < cfg.tol * (norm(m.x(z)) + 1e-8f);
                    z = next;
                    if (done)
                        break;
                }
                outputs.push_back(z);
            }
        }
        for (size_t i = 0; i < outputs.size(); ++i)
            m.g(outputs[i]) = m.x(inputs[i]);
        m.back();
        return outputs;
    };
    auto a = run(ref, false), b = run(fast, true);
    assert(ref.iterations == fast.iterations);
    for (size_t i = 0; i < a.size(); ++i)
        near(ref.x(a[i]), fast.x(b[i]));
    for (size_t i = 0; i < ref.p.size(); ++i)
        near(ref.p[i].g, fast.p[i].g);
}

void check_training_options() {
    std::mt19937 rng(42);
    // Two tokens, summed gradient 0.5, hence a mean gradient of 0.25.
    for (int method = 0; method <= Optimizer::AdamW; ++method) {
        Config c;
        c.d = 3;
        Optimizer o;
        o.method = method;
        Model model(c, rng, o);
        model.p[0].w[0] = 1;
        model.p[0].g[0] = .5f;
        model.update(.01f, 2);
        float expected[] = {.9975f, .9975f, .9f, .99f, .9899f};
        assert(std::abs(model.p[0].w[0] - expected[method]) < 1e-6f);
    }
    assert(std::abs(gram_bound({1, 1, -1, 1}, 2) - std::sqrt(2.)) < 1e-6);
    assert(gram_bound({1, 1, 1, 1}, 2) >= 2.);
    Sampling sampling;
    sampling.temperature = 0;
    assert(sampling.sample({-1, 3, 2}, rng) == 1);
    sampling.temperature = 1;
    sampling.top_p = .1f;
    for (int i = 0; i < 20; ++i)
        assert(sampling.sample({-1, 3, 2}, rng) == 1);
}

void check_upgrade() {
    Config c;
    c.d = 9;
    c.fast = 3;
    c.overlap = c.symmetric = c.learn_decay = true;
    c.context_gain = .25f;
    c.anchor_tau = 16;
    std::mt19937 rng(29);
    for (bool parallel : {true, false}) {
        c.parallel = parallel;
        Model m(c, rng);
        Model::DecodeCache cache(c.d);
        State state(c.d);
        for (int block = 0; block < 3; ++block) {
            std::string s;
            for (int i = 0; i < 35; ++i)
                s += char(rng() % 12);
            auto ids = m.forward(s, state);
            std::vector<V> logits;
            for (int id : ids)
                logits.push_back(m.x(id));
            for (int i = 0; i < 35; ++i)
                near(m.incremental(s[i], 35, cache), logits[i]);
        }
        const char *sample = "abcbabaccdcacbcde";
        State fresh(c.d);
        m.block(sample, fresh, true);
        auto &dec = m.p[5];
        int j = std::max_element(dec.g.begin(), dec.g.end(),
                                 [](float a, float b) { return std::abs(a) < std::abs(b); }) -
                dec.g.begin();
        float orig = dec.w[j];
        auto loss = [&](float change) {
            dec.w[j] = orig + change;
            m.refresh_decay();
            State tmp(c.d);
            return m.block(sample, tmp, false);
        };
        // Selective decay curves the loss along the logits, so keep the step small.
        double numeric = (loss(.0005f) - loss(-.0005f)) / .001;
        assert(std::abs(dec.g[j]) > 1e-6 && std::abs(dec.g[j] - numeric) < .00025);
        m.training.warmup = 2;
        m.training.clip = .01f;
        m.p[0].g[0] = 100;
        float start = m.p[0].w[0];
        m.update(1, 1);
        assert(m.last_lr == .5f && m.clipped == 1 && std::abs(m.p[0].w[0] - start) <= .00501f);
    }
}
// Overlapping blocks are independent: clean state, every block weighted by its tokens.
void check_stride() {
    Config c;
    c.d = 5;
    std::mt19937 rng(8);
    Model m(c, rng);
    const std::string text = "abcdefghijk";
    double sum = 0;
    for (auto [start, size] : {std::pair{0, 5}, {2, 5}, {4, 5}, {6, 5}}) {
        State fresh(c.d);
        sum += m.block(std::string_view(text).substr(start, size), fresh, false);
    }
    assert(std::abs(m.epoch(text, 4, 1, 0, false, nullptr, 2) - sum / 16) < 1e-6);
    // A stride of at least one block is the ordinary contiguous stream.
    assert(m.epoch(text, 4, 1, 0, false, nullptr, 4) == m.epoch(text, 4, 1, 0, false));
    assert(m.epoch(text, 4, 1, 0, false, nullptr, 9) == m.epoch(text, 4, 1, 0, false));
}
// Packed payloads, including a partial block and reserved codes.
void check_quantization() {
    V original(135);
    for (int i = 64; i < 135; ++i)
        original[i] = (i % 2 ? -1 : 1) * (i - 63) * .01f;
    for (int bits : {2, 3, 4, 6, 8, 16}) {
        V simulated(original.size()), restored(original.size());
        std::stringstream file;
        quant::encode(original, bits, &file, &simulated);
        assert(file.str().size() == quant::bytes(original.size(), bits));
        quant::read(file, restored, bits);
        assert(restored == simulated);
        int limit = (1 << (bits - 1)) - 1;
        for (size_t i = 0; i < original.size(); ++i)
            assert(std::abs(original[i] - restored[i]) <= .71f / (2 * limit) + 1e-6);
        std::stringstream again;
        quant::encode(restored, bits, &again, nullptr);
        assert(again.str() == file.str());
    }
    std::stringstream file;
    quant::encode(V{7.f, -7.f, 0.f}, 4, &file, nullptr);
    std::string data = file.str();
    assert(data.size() == 6 && uint8_t(data[4]) == 0x97 && data[5] == 0);
    auto reject = [](std::string bytes) {
        V out(3);
        std::stringstream in(bytes);
        try {
            quant::read(in, out, 4);
        } catch (const std::runtime_error &) {
            return;
        }
        assert(false);
    };
    reject(data.substr(0, 5));
    data[5] = 16;
    reject(data);
    data[5] = 8;
    reject(data);
}
int main() {
    check_quantization();
    check_upgrade();
    check_stride();
    // BF16 ties round to the even significand, also for negative values.
    assert(round_operand(1.f + 1.f / 256, Math::BF16) == 1.f);
    assert(round_operand(-1.f - 3.f / 256, Math::BF16) == -1.f - 2.f / 128);
    std::mt19937 generator(5);
    Param param(3, generator, 0);
    param.w = {1.002f, -1.007f, 0.f};
    Config math_cfg;
    math_cfg.math = Math::BF16;
    param.refresh(math_cfg);
    assert(param.cache[0] == 1 && param.cache[1] == -1.f - 1.f / 128);
#ifdef __FLT16_MANT_DIG__
    math_cfg.math = Math::FP16;
    param.refresh(math_cfg);
    assert(param.cache[0] == 1.f + 2.f / 1024);
#endif
    math_cfg.math = Math::FP32;
    param.refresh(math_cfg);
    assert(param.cache == param.w && param.w[0] == 1.002f);
    check_training_options();
#ifdef _OPENMP
    omp_set_num_threads(3);
#endif
    check_solver(9, .01f);
    check_solver(64, .0001f);
    std::mt19937 rng(12);
    for (float x : {-.1f, 1.f, 0.f, 1e-8f, 100.f})
        for (float y : {.1f, -1.f, 0.f, 1e-8f, -99.99f})
            assert(std::abs(Signed<float>(x).plus(Signed<float>(y)) - (x + y)) < 2e-5);
    for (int n : {1, 2, 3, 7, 32, 65, 127, 512, 4097}) {
        std::vector<V> data(n, V(3));
        for (auto &v : data)
            for (auto &z : v)
                z = float(rng() % 100) / 100;
        V a{.25f, .85f, .99998474f}, initial{.3f, .4f, .2f};
        auto s = scan(data, a, initial, false), p = scan(data, a, initial, true);
        for (int i = 0; i < n; ++i)
            near(s[i], p[i], .0001f);
    }
    Config cfg;
    cfg.d = 9;
    cfg.hi = 4;
    cfg.tol = 0;
    Model m(cfg, rng);
    State s(9);
    auto y = m.forward("abcdef", s);
    V prefix = m.x(y[2]);
    State other(9);
    auto alt = m.forward("abcxyz", other);
    near(prefix, m.x(alt[2]));
    State pieces(9);
    m.forward("ab", pieces);
    m.forward("cdef", pieces);
    near(s.h, pieces.h);
    assert(s.keys == pieces.keys);
    // Compare every output including the parallel refinement of 32 odd positions.
    std::string sample;
    for (int i = 0; i < 65; ++i)
        sample += char(i);
    State parallel(9), sequential(9);
    std::vector<V> reference;
    for (auto id : m.forward(sample, parallel))
        reference.push_back(m.x(id));
    m.c.parallel = false;
    auto result = m.forward(sample, sequential);
    for (size_t i = 0; i < result.size(); ++i)
        near(reference[i], m.x(result[i]));
    m.c.parallel = true;

    // A novel byte well inside a stream must be retained across block boundaries.
    Config keyCfg = cfg;
    keyCfg.anchors = 2;
    // Keys are the raw byte vectors only without the convolution.
    keyCfg.conv = 0;
    Model keyModel(keyCfg, rng);
    auto &emb = keyModel.p[0];
    std::fill(emb.w.begin(), emb.w.end(), 0.f);
    emb.w[0] = .05f;
    emb.w[10] = 1.f;
    keyModel.update(0);
    State bank(9);
    std::string chunk(32, char(0));
    keyModel.forward(chunk, bank);
    chunk[15] = 1;
    keyModel.forward(chunk, bank);
    chunk[15] = 0;
    keyModel.forward(chunk, bank);
    assert(bank.keys.size() == 2);
    assert(
        std::any_of(bank.keys.begin(), bank.keys.end(), [](const auto &k) { return k.second[1] == 1; }));

    State state(9);
    const char *text = "abacdefg";
    m.block(text, state, true);
    std::vector<V> grads;
    for (auto &v : m.p)
        grads.push_back(v.g);
    auto loss = [&]() {
        State tmp(9);
        for (auto &v : m.p)
            v.refresh(cfg);
        return m.block(text, tmp, false);
    };
    for (size_t i = 0; i < m.p.size(); ++i) {
        auto &grad = grads[i];
        int j = std::max_element(grad.begin(), grad.end(),
                                 [](float a, float b) { return std::abs(a) < std::abs(b); }) -
                grad.begin();
        assert(std::abs(grad[j]) > 1e-6);
        auto &w = m.p[i].w[j];
        float orig = w;
        w = orig + .002f;
        double a = loss();
        w = orig - .002f;
        double b = loss();
        w = orig;
        double numeric = (a - b) / .004;
        std::cout << "param " << i << " gradient " << grad[j] << " numerical " << numeric << "\n";
        assert(std::abs(numeric - grad[j]) < .00025);
    }
    m.update(0);
    auto path = std::filesystem::temp_directory_path() /
                ("modern-" + std::to_string(hlrc::Clock::now().time_since_epoch().count()));
    m.weights(path.string(), 7, false);
    Model copy(cfg, rng);
    copy.weights(path.string(), 7, true);
    std::filesystem::remove(path);
    auto seed = rng;
    assert(m.generate("ab", 7, 12, rng) == copy.generate("ab", 7, 12, seed));
    cfg.tol = 100;
    Model early(cfg, rng);
    State st(9);
    early.forward("a", st);
    assert(early.iterations == 2);
    for (int j : {0, 4, 8}) {
        std::vector<V> impulse(65537, V(9));
        impulse[0][j] = 1;
        auto res = scan(impulse, m.decay, V(9), true);
        int t = std::lround(-1 / std::log(m.decay[j]));
        float ratio = res[t][j] / res[0][j];
        assert(std::abs(ratio - std::pow(m.decay[j], t)) < .001);
        std::cout << "lag " << t << " retained " << ratio << "\n";
    }
    std::cout << "OK\n";
}

#pragma once
#include "architecture/options.hpp"
#include "quantization.hpp"
#include "training.hpp"
#include <cstring>
#include <deque>
#include <functional>
#include <set>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define HLRC_X86
#endif

namespace modern {
using V = std::vector<float>;
using IDs = std::vector<int>;
#ifdef HLRC_X86
__attribute__((target("avx2"))) inline float avx(const float *a, const float *b, int n) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    return std::accumulate(lanes, lanes + 8, std::inner_product(a + i, a + n, b + i, 0.f));
}
#endif
inline float dot(const float *a, const float *b, int n) {
#ifdef HLRC_X86
    if (__builtin_cpu_supports("avx2"))
        return avx(a, b, n);
#endif
    return std::inner_product(a, a + n, b, 0.f);
}
inline float norm(const V &x) { return std::sqrt(dot(x.data(), x.data(), x.size())); }

// Quantize the log first, then compensate its actual rounding error.
template <class F> struct Signed {
    F logmag, residual;
    int8_t sign;
    explicit Signed(float x) : logmag(0), residual(F(x)), sign(0) {
        if (std::abs(x) < 1e-7f || std::abs(x) > 60000)
            return;
        sign = x > 0 ? 1 : -1;
        logmag = F(std::log(std::abs(x)));
        residual = F(x - core());
    }
    float core() const { return sign * std::exp(float(logmag)); }
    float value() const { return core() + float(residual); }
    float plus(Signed b) const {
        if (!sign || !b.sign)
            return value() + b.value();
        if (logmag < b.logmag)
            return b.plus(*this);
        double delta = double(b.logmag) - double(logmag);
        double corr = sign == b.sign ? std::log1p(std::exp(delta))
                                     : (delta == 0 ? -INFINITY : std::log(-std::expm1(delta)));
        return sign * std::exp(double(logmag) + corr) + (double(residual) + double(b.residual));
    }
};
template <class F> V decode(const V &x) {
    V result;
    result.reserve(x.size());
    for (float z : x)
        result.push_back(Signed<F>(z).value());
    return result;
}

// Work-efficient inclusive scan of affine maps, with initial state folded into leaf zero.
// decays holds one vector shared by all positions or one vector per position.
inline std::vector<V> scan(const std::vector<V> &x, const std::vector<V> &decays, const V &initial,
                           bool parallel) {
    int n = x.size(), d = initial.size();
    auto decay = [&](int i) -> const V & { return decays[decays.size() == 1 ? 0 : i]; };
    std::vector<V> b(n, V(d)), a;
    if (parallel)
        for (int i = 0; i < n; ++i)
            a.push_back(decay(i));
    for (int i = 0; i < n; ++i) {
        const V &l = decay(i);
        for (int j = 0; j < d; ++j) {
            b[i][j] = (1 - l[j]) * x[i][j];
            if (!parallel || !i)
                b[i][j] += l[j] * (i ? b[i - 1][j] : initial[j]);
        }
    }
    if (!parallel)
        return b;
    auto merge = [&](int i, int k) {
        for (int j = 0; j < d; ++j) {
            b[i][j] += a[i][j] * b[i - k][j];
            a[i][j] *= a[i - k][j];
        }
    };
    int top = 1;
    while (top < n)
        top *= 2;
#ifdef _OPENMP
#pragma omp parallel if (n >= 32)
#endif
    {
        for (int k = 1; k < n; k *= 2) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 2 * k - 1; i < n; i += 2 * k)
                merge(i, k);
        }
        for (int k = top / 2; k; k /= 2) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 3 * k - 1; i < n; i += 2 * k)
                merge(i, k);
        }
    }
    return b;
}
inline std::vector<V> scan(const std::vector<V> &x, const V &decay, const V &initial, bool parallel) {
    return scan(x, std::vector<V>{decay}, initial, parallel);
}

struct Optimizer {
    enum Method { SGD, Momentum, RMSProp, Adam, AdamW };
    inline static const std::vector<std::string> names{"sgd", "momentum", "rmsprop", "adam", "adamw"};
    int method = SGD;
    bool tight = false;
    uint64_t step = 0;
    float decay = .01f;
    int buffers() const { return method == SGD ? 0 : method >= Adam ? 2 : 1; }
    void validate() const {
        if (method < 0 || method > AdamW || !(decay >= 0 && decay <= 1))
            throw std::invalid_argument("invalid optimizer or weight decay");
    }
    void select(const std::string &name) {
        method = std::find(names.begin(), names.end(), name) - names.begin();
        validate();
    }
};

struct Sampling {
    float temperature = 1, top_p = 1;
    int top_k = 0, seed = -1;
    void validate() const {
        if (!(temperature >= 0) || !std::isfinite(temperature) || !(top_p > 0 && top_p <= 1) ||
            top_k < 0 || top_k > 256 || seed < -1)
            throw std::invalid_argument("invalid sampling options");
    }
    int sample(V w, std::mt19937 &rng) const {
        auto largest = std::max_element(w.begin(), w.end());
        if (!temperature || top_k == 1)
            return largest - w.begin();
        float m = *largest;
        for (auto &z : w)
            z = std::exp((z - m) / temperature);
        if (top_k || top_p < 1) {
            IDs order(w.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return w[a] > w[b]; });
            if (top_k)
                for (size_t i = top_k; i < order.size(); ++i)
                    w[order[i]] = 0;
            double target = top_p * std::accumulate(w.begin(), w.end(), 0.), sum = 0;
            for (int i : order) {
                if (sum >= target)
                    w[i] = 0;
                sum += w[i];
            }
        }
        return std::discrete_distribution<int>(w.begin(), w.end())(rng);
    }
};

// For symmetric G = W^T W, lambda_max(G) <= max absolute row sum.
// Accumulate in double and include a small rounding margin.
inline double gram_bound(const V &w, int d) {
    std::vector<double> rows(d);
    // WW^T has the same nonzero eigenvalues and contiguous rows.
    for (int i = 0; i < d; ++i)
        for (int j = 0; j <= i; ++j) {
            double v = 0;
            for (int k = 0; k < d; ++k)
                v += double(w[i * d + k]) * w[j * d + k];
            rows[i] += std::abs(v);
            if (i != j)
                rows[j] += std::abs(v);
        }
    return std::sqrt(*std::max_element(rows.begin(), rows.end())) * (1 + 1e-7);
}

enum class Math { Log, Log16, FP32, FP16, BF16 };
inline const char *math_name(Math mode) {
    switch (mode) {
    case Math::Log:
        return "log";
    case Math::Log16:
        return "log16";
    case Math::FP32:
        return "fp32";
    case Math::FP16:
        return "fp16";
    case Math::BF16:
        return "bf16";
    }
    throw std::invalid_argument("invalid math mode");
}
inline Math parse_math(const std::string &name) {
    for (Math m : {Math::Log, Math::Log16, Math::FP32, Math::FP16, Math::BF16})
        if (name == math_name(m))
            return m;
    throw std::invalid_argument("--math expects fp32, log, log16, fp16 or bf16");
}
// Emulate reduced precision on CPUs without native low-precision vector arithmetic.
inline float round_operand(float x, Math mode) {
    if (!std::isfinite(x))
        throw std::overflow_error("nonfinite operand");
    if (mode == Math::BF16) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        uint32_t bits;
        std::memcpy(&bits, &x, 4);
        // Round to nearest, ties to even.
        bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
        std::memcpy(&x, &bits, 4);
    } else {
#ifdef __FLT16_MANT_DIG__
        if (std::abs(x) > 65504.f)
            throw std::overflow_error("FP16 operand overflow");
        x = float(_Float16(x));
#else
        throw std::runtime_error("FP16 unsupported");
#endif
    }
    if (!std::isfinite(x))
        throw std::overflow_error("nonfinite reduced precision operand");
    return x;
}

struct Config {
    research::Options arch;
    int d = 32, anchors = 4, levels = 4, lo = 2, hi = 16, threads = 4;
    float tol = 1e-4f, beta = .5f;
    bool parallel = true, carry = true, multi = true, static_keys = false;
    Math math = Math::Log;
    int weight_bits = 32;
    bool logarithmic() const { return math == Math::Log || math == Math::Log16; }
    bool reduced() const { return math == Math::FP16 || math == Math::BF16; }
    std::string kind = "hlrc";
    bool symmetric = false, overlap = false, learn_decay = false;
    float anchor_tau = 0, context_gain = 0;
    int fast = 0;
    // Base model since HLRCBIN9: a causal depthwise convolution over the byte vectors,
    // input-dependent L2 decay and RMS normalisation of the L3 input.
    int conv = 4;
    bool state_norm = true, selective = true;
    // Longest L2 time scale in bytes; the shortest is 4.
    float max_tau = 16;
    void check_memory() const {
        arch.validate(d);
        if (!std::isfinite(anchor_tau) || anchor_tau < 0 || !(context_gain >= 0 && context_gain <= 1) ||
            fast < 0 || fast > d)
            throw std::invalid_argument("invalid anchor-tau, context-gain or fast-channels");
        if (conv < 0 || conv > 64 || !std::isfinite(max_tau) || max_tau < 4 || max_tau > 1e9f)
            throw std::invalid_argument("conv-width must be 0-64 and max-tau 4 or more");
    }
};
// Trainable tensors in storage order. Model builds the same list.
inline std::vector<size_t> tensor_sizes(const Config &c) {
    size_t d = c.d;
    bool hlrc = c.kind == "hlrc";
    std::vector<size_t> sizes{256 * d, 256 * d};
    sizes.insert(sizes.end(), c.kind == "gru" || c.kind == "transformer" ? 6 : 2, d * d);
    if (!hlrc)
        return sizes;
    sizes.push_back(d);
    if (c.learn_decay)
        sizes.push_back(d);
    if (c.conv)
        sizes.push_back(c.conv * d);
    if (c.selective)
        sizes.push_back(d * d);
    if (c.arch.on(research::Shift))
        sizes.push_back(256 * d);
    if (c.arch.on(research::Associative)) {
        sizes.push_back((3 * d + c.arch.heads) * d);
        sizes.push_back(d * d);
    }
    return sizes;
}
struct Plateau {
    bool enabled = true;
    int patience = 3, stale = 0;
    float factor = .5f, delta = .001f, floor = .0001f;
    double best = -1;
    uint64_t dataset = 0;

    void validate() const {
        if (patience < 1 || stale < 0 || stale >= patience || !(factor > 0 && factor < 1) ||
            !std::isfinite(delta) || delta < 0 || !std::isfinite(floor) || floor < 0 ||
            !std::isfinite(best) || (best < 0 && (best != -1 || stale)))
            throw std::invalid_argument("invalid plateau parameters or state");
    }
    void reset() {
        stale = 0;
        best = -1;
    }
    void bind(std::string_view validation) {
        // Detect changed validation bytes even when the file name stays the same.
        uint64_t id = 14695981039346656037ULL;
        for (unsigned char ch : validation)
            id = (id ^ ch) * 1099511628211ULL;
        if (dataset != id)
            reset();
        dataset = id;
    }
    float next(double loss, float lr) {
        if (!enabled)
            return lr;
        if (best < 0 || loss < best - delta) {
            best = loss;
            stale = 0;
        } else if (++stale >= patience) {
            stale = 0;
            return std::min(lr, std::max(floor, lr * factor));
        }
        return lr;
    }
};

// Native-endian FP32. Reject incompatible hosts before allocating weights.
struct ModelHeader {
    static constexpr std::string_view magic = "HLRCBIN9";
    static constexpr uint32_t header_bytes = 272;
    Config config;
    int length = 64, batch = 64;
    float lr = .05f;
    uint64_t epochs = 0;
    Plateau schedule{};
    Optimizer opt{};
    Training training{};
    bool compact = false;
    size_t payload_size() const {
        size_t result = 0;
        for (size_t n : tensor_sizes(config))
            result += quant::bytes(n, config.weight_bits);
        if (!compact)
            result += size_t(count()) * 4 * opt.buffers();
        return result;
    }

    uint32_t count() const {
        size_t n = 0;
        for (size_t k : tensor_sizes(config))
            n += k;
        if (n > UINT32_MAX)
            throw std::runtime_error("too many parameters");
        return n;
    }
    void validate() const {
        const auto &a = config;
        if (!quant::valid(a.weight_bits) || (compact && opt.step))
            throw std::runtime_error("invalid weight format");
        training.validate();
        config.check_memory();
        schedule.validate();
        opt.validate();
        if ((a.kind != "hlrc" && a.kind != "rnn" && a.kind != "gru" && a.kind != "transformer") ||
            a.d < 1 || a.d > 2048 || length < 2 || length > 1048576 || batch < 1 || !std::isfinite(lr) ||
            lr < 0 || !std::isfinite(a.tol) || a.tol < 0 || !(a.beta >= 0 && a.beta <= 1) ||
            a.anchors < 0 || a.levels < 0 || a.levels > 20 || a.lo < 1 || a.hi < a.lo || a.hi > 512 ||
            a.threads < 1 || a.threads > 256)
            throw std::runtime_error("invalid model header");
    }
    // Explicit field order: no struct padding, pointers or implementation-defined bool sizes.
    void write(std::ostream &out) const {
        validate();
        auto word = [&](uint32_t v) { out.write(reinterpret_cast<const char *>(&v), 4); };
        auto real = [&](float v) { out.write(reinterpret_cast<const char *>(&v), 4); };
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
        out.write(magic.data(), magic.size());
        word(header_bytes);
        word(0x01020304);
        word(256);
        word(config.weight_bits);
        word(count());
        char kind[12] = {};
        std::copy(config.kind.begin(), config.kind.end(), kind);
        out.write(kind, 12);
        word(config.d);
        word(length);
        word(config.anchors);
        word(config.levels);
        word(config.lo);
        word(config.hi);
        real(config.tol);
        real(config.beta);
        word(config.multi | config.static_keys << 1 | config.carry << 2 |
             (config.math == Math::Log16) << 3 | config.logarithmic() << 4 | config.parallel << 5);
        word(config.threads);
        word(batch);
        real(lr);
        word(uint32_t(epochs));
        word(uint32_t(epochs >> 32));
        word(schedule.enabled);
        word(schedule.patience);
        word(schedule.stale);
        real(schedule.factor);
        real(schedule.delta);
        real(schedule.floor);
        out.write(reinterpret_cast<const char *>(&schedule.best), 8);
        word(uint32_t(schedule.dataset));
        word(uint32_t(schedule.dataset >> 32));
        word(opt.method);
        word(opt.tight);
        word(uint32_t(opt.step));
        word(uint32_t(opt.step >> 32));
        real(opt.decay);
        word(config.symmetric | config.overlap << 1 | config.learn_decay << 2 |
             (config.math == Math::FP16) << 3 | (config.math == Math::BF16) << 4);
        real(config.anchor_tau);
        real(config.context_gain);
        word(config.fast);
        real(training.clip);
        word(training.warmup);
        word(training.warmed);
        word(training.patience);
        word(training.stale);
        out.write(reinterpret_cast<const char *>(&training.best), 8);
        word(uint32_t(training.dataset));
        word(uint32_t(training.dataset >> 32));
        word(compact);
        config.arch.write(word, real);
        word(config.conv);
        word(config.state_norm | config.selective << 1);
        real(config.max_tau);
        word(0);
    }
    static ModelHeader read(std::istream &in) {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
        ModelHeader h;
        auto &a = h.config;
        auto fail = []() { throw std::runtime_error("invalid or unsupported weights header"); };
        auto word = [&]() {
            uint32_t v;
            if (!in.read(reinterpret_cast<char *>(&v), 4))
                fail();
            return v;
        };
        auto integer = [&]() {
            auto v = word();
            if (v > INT_MAX)
                fail();
            return int(v);
        };
        auto real = [&]() {
            float v;
            if (!in.read(reinterpret_cast<char *>(&v), 4))
                fail();
            return v;
        };
        char tag[8];
        if (!in.read(tag, 8) || std::string_view(tag, 8) != magic || word() != header_bytes ||
            word() != 0x01020304 || word() != 256)
            fail();
        a.weight_bits = integer();
        uint32_t n = word();
        char kind[12];
        if (!in.read(kind, 12))
            fail();
        a.kind.assign(kind, std::find(kind, kind + 12, '\0'));
        a.d = integer();
        h.length = integer();
        a.anchors = integer();
        a.levels = integer();
        a.lo = integer();
        a.hi = integer();
        a.tol = real();
        a.beta = real();
        auto flags = word();
        if (flags > 63)
            fail();
        a.multi = flags & 1;
        a.static_keys = flags & 2;
        a.carry = flags & 4;
        if ((flags & 24) == 8)
            fail();
        a.math = flags & 8 ? Math::Log16 : flags & 16 ? Math::Log : Math::FP32;
        a.parallel = flags & 32;
        a.threads = integer();
        h.batch = integer();
        h.lr = real();
        h.epochs = word();
        h.epochs |= uint64_t(word()) << 32;
        auto &s = h.schedule;
        auto enabled = word();
        if (enabled > 1)
            fail();
        s.enabled = enabled;
        s.patience = integer();
        s.stale = integer();
        s.factor = real();
        s.delta = real();
        s.floor = real();
        if (!in.read(reinterpret_cast<char *>(&s.best), 8))
            fail();
        s.dataset = word();
        s.dataset |= uint64_t(word()) << 32;
        h.opt.method = integer();
        auto tight = word();
        if (tight > 1)
            fail();
        h.opt.tight = tight;
        h.opt.step = word();
        h.opt.step |= uint64_t(word()) << 32;
        h.opt.decay = real();
        auto extra = word();
        if (extra > 31 || (extra & 24) == 24 || ((extra & 24) && a.logarithmic()))
            fail();
        if (extra & 8)
            a.math = Math::FP16;
        if (extra & 16)
            a.math = Math::BF16;
        a.symmetric = extra & 1;
        a.overlap = extra & 2;
        a.learn_decay = extra & 4;
        a.anchor_tau = real();
        a.context_gain = real();
        a.fast = integer();
        auto &t = h.training;
        t.clip = real();
        t.warmup = integer();
        t.warmed = integer();
        t.patience = integer();
        t.stale = integer();
        if (!in.read(reinterpret_cast<char *>(&t.best), 8))
            fail();
        t.dataset = word();
        t.dataset |= uint64_t(word()) << 32;
        auto flag = word();
        if (flag > 1)
            fail();
        h.compact = flag;
        a.arch.read(integer, real);
        a.conv = integer();
        auto base = word();
        if (base > 3)
            fail();
        a.state_norm = base & 1;
        a.selective = base & 2;
        a.max_tau = real();
        if (word())
            fail();
        if (a.kind != "hlrc" && (a.arch.mask || a.conv || a.state_norm || a.selective))
            fail();
        if (n != h.count())
            fail();
        h.validate();
        auto start = in.tellg();
        in.seekg(0, std::ios::end);
        if (!in || in.tellg() - start != std::streamoff(h.payload_size()))
            throw std::runtime_error("incorrect weights size");
        in.seekg(start);
        return h;
    }
    void show() const {
        const auto &a = config;
        std::cout << "version=" << magic.back() << " model=" << a.kind << " dim=" << a.d
                  << " seq_len=" << length << " vocab=256 weight_type=" << quant::name(a.weight_bits)
                  << " compact=" << compact << " params=" << count() << " anchors=" << a.anchors
                  << " levels=" << a.levels << " min_iters=" << a.lo << " max_iters=" << a.hi
                  << " tol=" << a.tol << " beta=" << a.beta << " multi=" << a.multi
                  << " static=" << a.static_keys << " carry=" << a.carry
                  << " math=" << math_name(a.kind == "hlrc" ? a.math : Math::FP32);
        std::cout << " architecture=" << a.arch.label()
                  << " phase_channels=" << a.arch.phase_dim(a.d) << " error_decay=" << a.arch.rho
                  << " error_gain=" << a.arch.error_gain << " transition_slots=" << a.arch.slots
                  << " anchor_exploration=" << a.arch.exploration
                  << " solver_history=" << a.arch.history << " second_order_gain=" << a.arch.gain
                  << " boundary_threshold=" << a.arch.threshold
                  << " hypothesis_dim=" << a.arch.width << " associative_heads=" << a.arch.heads;
        std::cout << " conv_width=" << a.conv << " state_norm=" << a.state_norm
                  << " selective_decay=" << a.selective << " max_tau=" << a.max_tau;
        std::cout << " symmetric=" << a.symmetric << " anchor_tau=" << a.anchor_tau
                  << " context_gain=" << a.context_gain << " overlap=" << a.overlap
                  << " fast_channels=" << a.fast << " learn_decay=" << a.learn_decay
                  << " clip_norm=" << training.clip << " warmup=" << training.warmed << "/"
                  << training.warmup << " early_patience=" << training.patience
                  << " early_stale=" << training.stale << " minimum_val_loss=" << training.best;
        std::cout << " parallel=" << a.parallel << " threads=" << a.threads
                  << " batch_size=" << batch << " lr=" << lr << " trained_epochs=" << epochs;
        std::cout << " optimizer=" << Optimizer::names[opt.method] << " step=" << opt.step
                  << " norm_bound=" << (opt.tight ? "gram" : "classic") << " weight_decay=" << opt.decay;
        std::cout << " lr_scheduler=" << (schedule.enabled ? "plateau" : "off")
                  << " lr_patience=" << schedule.patience << " lr_factor=" << schedule.factor
                  << " lr_min_delta=" << schedule.delta << " min_lr=" << schedule.floor
                  << " stale=" << schedule.stale;
        if (schedule.best >= 0)
            std::cout << " best_val_loss=" << schedule.best;
        std::cout << '\n';
    }
};

struct Param {
    V w, g, cache, first, second;
    Param(int n, std::mt19937 &rng, float sd) : w(n), g(n) {
        std::normal_distribution<float> dist(0, sd);
        if (sd)
            for (float &z : w)
                z = dist(rng);
    }
    void refresh(const Config &c) {
        std::fill(g.begin(), g.end(), 0);
        cache = w;
        if (c.weight_bits != 32)
            quant::encode(w, c.weight_bits, nullptr, &cache);
        if (c.reduced() && c.kind == "hlrc") {
            for (float &z : cache)
                z = round_operand(z, c.math);
            return;
        }
        if (!c.logarithmic() || c.kind != "hlrc")
            return;
#ifdef __FLT16_MANT_DIG__
        if (c.math == Math::Log16) {
            cache = decode<_Float16>(cache);
            return;
        }
#else
        if (c.math == Math::Log16)
            throw std::runtime_error("FP16 unsupported");
#endif
        cache = decode<float>(cache);
    }
};

// Update independent columns together; never horizontally reduce the gradients.
#ifdef HLRC_X86
__attribute__((target("avx2"))) inline void backward_avx(const float *w, float *dw, const float *src,
                                                         const float *dy, float *dx, int d, int rows) {
    for (int i = 0; i < rows; ++i, w += d, dw += d) {
        const __m256 scale = _mm256_set1_ps(dy[i]);
        int j = 0;
        for (; j + 8 <= d; j += 8) {
            _mm256_storeu_ps(dx + j, _mm256_add_ps(_mm256_loadu_ps(dx + j),
                                                   _mm256_mul_ps(scale, _mm256_loadu_ps(w + j))));
            _mm256_storeu_ps(dw + j, _mm256_add_ps(_mm256_loadu_ps(dw + j),
                                                   _mm256_mul_ps(scale, _mm256_loadu_ps(src + j))));
        }
        for (; j < d; ++j) {
            dx[j] += dy[i] * w[j];
            dw[j] += dy[i] * src[j];
        }
    }
}
#endif
inline void dense_backward(Param &p, const float *src, const float *dy, float *dx, int d, int rows) {
#ifdef HLRC_X86
    if (__builtin_cpu_supports("avx2"))
        return backward_avx(p.cache.data(), p.g.data(), src, dy, dx, d, rows);
#endif
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < d; ++j) {
            dx[j] += dy[i] * p.cache[i * d + j];
            p.g[i * d + j] += dy[i] * src[j];
        }
}

// Vector reverse-mode tape. Node indices remain valid when storage grows.
struct Tape {
    struct Node {
        V x, g;
    };
    std::deque<Node> nodes;
    std::vector<std::function<void()>> ops;
    size_t used = 0;
    Tape() = default;
    Tape(const Tape &) = delete;
    Tape &operator=(const Tape &) = delete;
    void reset() {
        used = 0;
        ops.clear();
    }
    int allocate(size_t size) {
        if (used == nodes.size())
            nodes.emplace_back();
        nodes[used].x.resize(size);
        nodes[used].g.assign(size, 0);
        return used++;
    }
    int put(const V &v) {
        int id = allocate(v.size());
        nodes[id].x = v;
        return id;
    }
    V &x(int i) { return nodes[i].x; }
    V &g(int i) { return nodes[i].g; }
    void back() {
        for (auto it = ops.rbegin(); it != ops.rend(); ++it)
            (*it)();
    }
    int row(Param &p, int i, int d) {
        int u = allocate(d);
        std::copy_n(p.cache.data() + i * d, d, x(u).data());
        ops.emplace_back([=, &p] {
            for (int j = 0; j < d; ++j)
                p.g[i * d + j] += g(u)[j];
        });
        return u;
    }
    int linear(Param &p, int a) {
        int d = x(a).size(), m = p.w.size() / d;
        V y(m);
        for (int i = 0; i < m; ++i)
            y[i] = dot(&p.cache[i * d], x(a).data(), d);
        int u = put(y);
        ops.emplace_back([=, &p] { dense_backward(p, x(a).data(), g(u).data(), g(a).data(), d, m); });
        return u;
    }
    int add(int a, int b, float l = 1, float r = 1) {
        V y = x(a);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] = l * y[i] + r * x(b)[i];
        int u = put(y);
        ops.emplace_back([=] {
            for (size_t i = 0; i < g(u).size(); ++i) {
                g(a)[i] += l * g(u)[i];
                g(b)[i] += r * g(u)[i];
            }
        });
        return u;
    }
    int mul(int a, int b) {
        V y = x(a);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] *= x(b)[i];
        int u = put(y);
        ops.emplace_back([=] {
            for (size_t i = 0; i < g(u).size(); ++i) {
                g(a)[i] += x(b)[i] * g(u)[i];
                g(b)[i] += x(a)[i] * g(u)[i];
            }
        });
        return u;
    }
    int act(int a, bool sigmoid = false) {
        V y = x(a);
        for (auto &z : y)
            z = sigmoid ? 1 / (1 + std::exp(-z)) : std::tanh(z);
        int u = put(y);
        ops.emplace_back([=] {
            for (size_t i = 0; i < g(u).size(); ++i) {
                float v = x(u)[i];
                g(a)[i] += g(u)[i] * (sigmoid ? v * (1 - v) : 1 - v * v);
            }
        });
        return u;
    }
    // Sparse tanh attention or dense causal softmax for the Transformer control.
    int attend(int q, IDs keys, IDs values, bool sparse) {
        int d = x(q).size();
        float scale = 1 / std::sqrt(float(d));
        V w, y(d);
        for (int k : keys)
            w.push_back(dot(x(q).data(), x(k).data(), d) * scale);
        if (sparse)
            for (float &z : w)
                z = .25f * std::tanh(z);
        else {
            float m = *std::max_element(w.begin(), w.end()), s = 0;
            for (float &z : w)
                s += (z = std::exp(z - m));
            for (float &z : w)
                z /= s;
        }
        for (size_t i = 0; i < w.size(); ++i)
            for (int j = 0; j < d; ++j)
                y[j] += w[i] * x(values[i])[j];
        int u = put(y);
        ops.emplace_back([=] {
            float avg = dot(g(u).data(), x(u).data(), d);
            for (size_t i = 0; i < w.size(); ++i) {
                float dw = dot(g(u).data(), x(values[i]).data(), d);
                float ds = scale * (sparse ? dw * (.25f - 4 * w[i] * w[i]) : w[i] * (dw - avg));
                for (int j = 0; j < d; ++j) {
                    g(q)[j] += ds * x(keys[i])[j];
                    g(keys[i])[j] += ds * x(q)[j];
                    g(values[i])[j] += w[i] * g(u)[j];
                }
            }
        });
        return u;
    }
};
} // namespace modern
#include "architecture/memory.hpp"
namespace modern {
struct State {
    research::Memory memory;
    V h;
    std::vector<std::pair<float, V>> keys;
    // Raw byte vectors before the current block, oldest first, for the causal convolution.
    std::vector<V> past;
    // Previous byte for byte-shift, -1 at the start of a sequence.
    int last = -1;
    // Associative memory matrices, heads x (d/heads) x (d/heads).
    V assoc;
    explicit State(int d) : h(d) {}
};

struct Model : Tape {
    research::Rotation rotation;
    research::Counters counters;
    std::vector<research::Mixing> mixing;
    bool accelerated() const { return c.arch.on(research::Adaptive) || c.arch.on(research::Anderson); }
    Config c;
    int d;
    size_t iterations = 0;
    V decay;
    Training training;
    std::deque<Param> p;
    // Optional tensors; -1 when absent.
    int conv_p = -1, gate_p = -1, shift_p = -1, assoc_p = -1;
    Model(Config cfg, std::mt19937 &rng, Optimizer optimizer = {})
        : rotation(0), c(cfg), d(c.d), opt(optimizer) {
        if (d < 1 || d > 2048 || c.anchors < 0 || c.levels < 0 || c.levels > 20 || c.lo < 1 ||
            c.hi < c.lo || c.hi > 512 || !(c.tol >= 0) || !(c.beta >= 0 && c.beta <= 1))
            throw std::invalid_argument("model dimensions");
        if (c.kind != "hlrc") {
            c.conv = 0;
            c.state_norm = c.selective = false;
        }
        c.check_memory();
        rotation = research::Rotation(c.arch.phase_dim(d));
        decay.assign(d, .85f);
        for (int j = 0; j < d && c.multi; ++j)
            decay[j] = std::exp(-1 / std::exp(std::log(4.) + std::log(c.max_tau / 4.) * j / std::max(1, d - 1)));
        // Reserve fast channels for local byte order, keeping long time scales.
        for (int j = 0; j < c.fast; ++j)
            decay[j] = .1f + .5f * float(j) / std::max(1, c.fast - 1);
        for (int i = 0; i < 2; ++i)
            p.emplace_back(256 * d, rng, .08f);
        int count = c.kind == "hlrc"          ? 2
                    : c.kind == "rnn"         ? 2
                    : c.kind == "gru"         ? 6
                    : c.kind == "transformer" ? 6
                                              : 0;
        if (!count)
            throw std::invalid_argument("unknown model");
        for (int i = 0; i < count; ++i)
            p.emplace_back(d * d, rng, .6f / std::sqrt(float(d)));
        if (c.kind == "hlrc")
            p.emplace_back(d, rng, 0);
        if (c.kind == "hlrc" && c.learn_decay) {
            p.emplace_back(d, rng, 0);
            for (int j = 0; j < d; ++j)
                p[5].w[j] = std::log(decay[j] / (1 - decay[j]));
        }
        auto tensor = [&](size_t n, float sd) {
            p.emplace_back(n, rng, sd);
            return int(p.size()) - 1;
        };
        if (c.kind == "hlrc") {
            if (c.conv)
                conv_p = tensor(c.conv * d, .3f);
            // Zero gate weights start from the fixed time scales.
            if (c.selective)
                gate_p = tensor(d * d, 0);
            if (c.arch.on(research::Shift))
                shift_p = tensor(256 * d, .08f);
            if (c.arch.on(research::Associative)) {
                assoc_p = tensor((3 * d + c.arch.heads) * d, .6f / std::sqrt(float(d)));
                tensor(d * d, .6f / std::sqrt(float(d)));
            }
        }
        auto sizes = tensor_sizes(c);
        if (sizes.size() != p.size())
            throw std::logic_error("tensor layout");
        for (size_t k = 0; k < p.size(); ++k)
            if (sizes[k] != p[k].w.size())
                throw std::logic_error("tensor layout");
        update(0);
    }
    void refresh_decay() {
        if (c.kind == "hlrc" && c.learn_decay)
            for (int j = 0; j < d; ++j)
                decay[j] = 1.f / (1.f + std::exp(-(c.weight_bits == 32 ? p[5].w[j] : p[5].cache[j])));
    }
    bool convolving() const { return c.conv && conv_p >= 0; }
    bool selective() const { return c.selective && gate_p >= 0; }
    bool shifting() const { return c.arch.on(research::Shift) && shift_p >= 0; }
    bool associative() const { return c.arch.on(research::Associative) && assoc_p >= 0; }
    Optimizer opt;
    Sampling sampling;
    bool diagnostics = false;
    std::vector<double> grad_sq;
    size_t batches = 0, saturated = 0, activations = 0, positions = 0, total_steps = 0;
    size_t replaced = 0, converged = 0, clipped = 0;
    double residual = 0;
    bool measuring = false;
    std::array<double, 16> phase_loss{};
    std::array<size_t, 16> phase_count{};
    void begin_stats() {
        counters = {};
        replaced = converged = clipped = 0;
        residual = 0;
        phase_loss.fill(0);
        phase_count.fill(0);
        grad_sq.assign(p.size(), 0);
        batches = saturated = activations = positions = total_steps = 0;
    }
    std::string stats() const {
        std::ostringstream s;
        s << std::setprecision(4);
        if (batches) {
            s << " grad_norm=[";
            for (size_t i = 0; i < grad_sq.size(); ++i)
                s << (i ? "," : "") << std::sqrt(grad_sq[i] / std::max<size_t>(1, batches));
            s << "]";
        }
        if (activations)
            s << " L3_sat=" << 100. * saturated / activations
              << "% iters=" << double(total_steps) / positions;
        if (positions)
            s << " L3_residual=" << residual / positions
              << " L3_converged=" << 100. * converged / positions << "% anchor_replacements=" << replaced
              << " clipped=" << clipped;
        return s.str() + counters.show(c.arch, d);
    }
    std::string phase_stats() const {
        std::ostringstream s;
        s << std::setprecision(4) << " loss_mod16=[";
        for (size_t j = 0; j < 16; ++j) {
            if (j)
                s << ",";
            if (phase_count[j])
                s << phase_loss[j] / phase_count[j];
            else
                s << "-";
        }
        return s.str() + "]";
    }
    float last_lr = 0;
    void update(float lr, size_t tokens = 0) {
        if (tokens) {
            last_lr = lr = training.rate(lr);
            if (training.warmed < training.warmup)
                ++training.warmed;
            if (training.clip > 0) {
                double sq = 0;
                for (auto &v : p)
                    for (float z : v.g)
                        sq += double(z) * z;
                double norm = std::sqrt(sq) / tokens;
                if (!std::isfinite(norm))
                    throw std::runtime_error("nonfinite gradient");
                if (norm > training.clip) {
                    float scale = training.clip / norm;
                    for (auto &v : p)
                        for (float &z : v.g)
                            z *= scale;
                    ++clipped;
                }
            }
        }
        if (tokens && opt.method != Optimizer::SGD && ++opt.step == 0)
            throw std::overflow_error("optimizer step overflow");
        if (tokens && diagnostics)
            ++batches;
        const double corr1 = opt.method >= Optimizer::Adam ? 1 - std::pow(.9, double(opt.step)) : 1;
        const double corr2 = opt.method >= Optimizer::Adam ? 1 - std::pow(.999, double(opt.step)) : 1;
        const float scale = tokens ? lr / tokens : lr;
        for (size_t k = 0; k < p.size(); ++k) {
            auto &v = p[k];
            if (tokens) {
                if (opt.buffers())
                    v.first.resize(v.w.size());
                if (opt.buffers() == 2)
                    v.second.resize(v.w.size());
            }
            for (size_t j = 0; j < v.w.size(); ++j) {
                float change = scale * v.g[j];
                if (tokens && (diagnostics || opt.buffers())) {
                    float grad = v.g[j] / tokens;
                    if (diagnostics)
                        grad_sq[k] += double(grad) * grad;
                    if (opt.buffers()) {
                        float &m = v.first[j];
                        if (opt.method == Optimizer::Momentum) {
                            m = .9f * m + grad;
                            change = lr * m;
                        } else if (opt.method == Optimizer::RMSProp) {
                            m = .99f * m + .01f * grad * grad;
                            change = lr * grad / (std::sqrt(m) + 1e-8f);
                        } else {
                            float &r = v.second[j];
                            m = .9f * m + .1f * grad;
                            r = .999f * r + .001f * grad * grad;
                            change = lr * (m / corr1) / (std::sqrt(r / corr2) + 1e-8);
                            if (opt.method == Optimizer::AdamW && !(c.kind == "hlrc" && k >= 4))
                                change += lr * opt.decay * v.w[j];
                        }
                        if (!std::isfinite(m) || (opt.buffers() == 2 && !std::isfinite(v.second[j])))
                            throw std::runtime_error("nonfinite optimizer state");
                    }
                }
                v.w[j] -= std::clamp(change, -5.f, 5.f);
                if (!std::isfinite(v.w[j]))
                    throw std::runtime_error("nonfinite weight");
            }
        }
        if (c.kind == "hlrc") {
            // ||W||2 <= sqrt(||W||1 ||W||inf).
            V col(d);
            float maxrow = 0;
            for (int i = 0; i < d; ++i) {
                float row_sum = 0;
                for (int j = 0; j < d; ++j) {
                    float z = std::abs(p[2].w[i * d + j]);
                    col[j] += z;
                    row_sum += z;
                }
                maxrow = std::max(maxrow, row_sum);
            }
            float bound = std::sqrt(maxrow * *std::max_element(col.begin(), col.end()));
            if (opt.tight && bound > .98f)
                bound = std::min<double>(bound, gram_bound(p[2].w, d));
            if (bound > .98f)
                for (float &w : p[2].w)
                    w *= .98f / bound;
        }
        for (auto &v : p)
            v.refresh(c);
        refresh_decay();
    }
    V decay_logits() const {
        V base(d);
        for (int j = 0; j < d; ++j)
            base[j] = std::log(decay[j] / (1 - decay[j]));
        return base;
    }
    // Input-dependent decay: lambda = sigmoid(logit(decay) + W a).
    void gate(const float *a, const V &base, V &out) const {
        const float *w = p[gate_p].cache.data();
        for (int j = 0; j < d; ++j)
            out[j] = 1 / (1 + std::exp(-(base[j] + dot(w + j * d, a, d))));
    }
    IDs recurrence(const IDs &inputs, const V &initial) {
        int n = inputs.size();
        std::vector<V> data;
        for (int a : inputs)
            data.push_back(x(a));
        auto lam = std::make_shared<std::vector<V>>();
        if (selective()) {
            lam->assign(n, V(d));
            V base = decay_logits();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (c.parallel && n >= 32)
#endif
            for (int t = 0; t < n; ++t)
                gate(data[t].data(), base, (*lam)[t]);
        } else
            lam->push_back(decay);
        auto at = [lam](int t) -> const V & { return (*lam)[lam->size() == 1 ? 0 : t]; };
        IDs states;
        for (auto &v : scan(data, *lam, initial, c.parallel)) {
            int t = states.size();
            if (!rotation.cs.empty())
                rotation.step(t ? x(states.back()) : initial, data[t], at(t), v);
            states.push_back(put(v));
        }
        ops.emplace_back([=] {
            const bool gated = lam->size() > 1;
            V dl(d);
            for (int t = int(states.size()) - 1; t >= 0; --t) {
                const V &l = at(t);
                std::fill(dl.begin(), dl.end(), 0);
                if (!rotation.cs.empty())
                    rotation.backward(g(states[t]), x(inputs[t]), initial, t ? &x(states[t - 1]) : nullptr,
                                      l, g(inputs[t]), t ? &g(states[t - 1]) : nullptr, &dl);
                for (int j = 2 * rotation.cs.size(); j < d; ++j) {
                    float grad = g(states[t])[j];
                    float previous = t ? x(states[t - 1])[j] : initial[j];
                    dl[j] += grad * (previous - x(inputs[t])[j]) * l[j] * (1 - l[j]);
                    g(inputs[t])[j] += (1 - l[j]) * grad;
                    if (t)
                        g(states[t - 1])[j] += l[j] * grad;
                }
                if (c.learn_decay)
                    for (int j = 0; j < d; ++j)
                        p[5].g[j] += dl[j];
                if (gated)
                    dense_backward(p[gate_p], x(inputs[t]).data(), dl.data(), g(inputs[t]).data(), d, d);
            }
        });
        return states;
    }
    // Causal depthwise convolution with a residual path: a_t + sum_k w_k * a_{t-k}.
    IDs convolve(const IDs &inputs, std::vector<V> &past) {
        const int n = inputs.size(), k = c.conv;
        past.resize(k - 1, V(d));
        auto earlier = std::make_shared<std::vector<V>>(past);
        IDs out(n);
        const float *w = p[conv_p].cache.data();
        auto source = [this, earlier, inputs, k](int t, int i) -> const V & {
            return t - i >= 0 ? x(inputs[t - i]) : (*earlier)[k - 1 + t - i];
        };
        for (int t = 0; t < n; ++t) {
            V y = x(inputs[t]);
            for (int i = 0; i < k; ++i) {
                const V &src = source(t, i);
                for (int j = 0; j < d; ++j)
                    y[j] += w[i * d + j] * src[j];
            }
            out[t] = put(y);
        }
        for (int t = 0; t < n && k > 1; ++t) {
            past.erase(past.begin());
            past.push_back(x(inputs[t]));
        }
        ops.emplace_back([=] {
            auto &wp = p[conv_p];
            for (int t = n - 1; t >= 0; --t) {
                const V &gy = g(out[t]);
                for (int j = 0; j < d; ++j)
                    g(inputs[t])[j] += gy[j];
                for (int i = 0; i < k; ++i) {
                    const V &src = source(t, i);
                    for (int j = 0; j < d; ++j) {
                        wp.g[i * d + j] += gy[j] * src[j];
                        if (t - i >= 0)
                            g(inputs[t - i])[j] += wp.cache[i * d + j] * gy[j];
                    }
                }
            }
        });
        return out;
    }
    // y = h / rms(h).
    int rms_norm(int a) {
        V y = x(a);
        float scale = 1 / std::sqrt(dot(y.data(), y.data(), d) / d + 1e-5f);
        for (float &z : y)
            z *= scale;
        int u = put(y);
        ops.emplace_back([=] {
            float inner = dot(g(u).data(), x(u).data(), d) / d;
            for (int j = 0; j < d; ++j)
                g(a)[j] += scale * (g(u)[j] - x(u)[j] * inner);
        });
        return u;
    }
    // DeltaNet: per head read o = S q, then S += beta (v - S k) k^T with unit q and k.
    // The matrices carry across blocks without gradient.
    IDs associate(const IDs &inputs, V &memory) {
        const int n = inputs.size(), heads = c.arch.heads, e = d / heads, width = 3 * d + heads;
        memory.resize(size_t(heads) * e * e);
        auto saved = std::make_shared<std::vector<V>>();
        auto proj = std::make_shared<std::vector<V>>(n);
        auto norms = std::make_shared<std::vector<V>>(n, V(2 * heads));
        IDs reads(n);
        const float *w = p[assoc_p].cache.data();
        for (int t = 0; t < n; ++t) {
            V &u = (*proj)[t];
            u.resize(width);
            for (int i = 0; i < width; ++i)
                u[i] = dot(w + size_t(i) * d, x(inputs[t]).data(), d);
            for (int h = 0; h < heads; ++h)
                for (int part = 0; part < 2; ++part) {
                    float *v = u.data() + part * d + h * e;
                    float r = std::sqrt(dot(v, v, e)) + 1e-6f;
                    (*norms)[t][2 * h + part] = r;
                    for (int j = 0; j < e; ++j)
                        v[j] /= r;
                }
            saved->push_back(memory);
            V o(d);
            for (int h = 0; h < heads; ++h) {
                float *S = memory.data() + size_t(h) * e * e;
                const float *q = u.data() + h * e, *key = u.data() + d + h * e, *v = u.data() + 2 * d + h * e;
                float beta = 1 / (1 + std::exp(-u[3 * d + h]));
                for (int i = 0; i < e; ++i)
                    o[h * e + i] = dot(S + i * e, q, e);
                for (int i = 0; i < e; ++i) {
                    float delta = beta * (v[i] - dot(S + i * e, key, e));
                    for (int j = 0; j < e; ++j)
                        S[i * e + j] += delta * key[j];
                }
            }
            reads[t] = put(o);
        }
        ops.emplace_back([=] {
            auto &wp = p[assoc_p];
            V dS(size_t(heads) * e * e), du(width), pre(width), dk(e), dq(e), diff(e);
            for (int t = n - 1; t >= 0; --t) {
                const V &u = (*proj)[t], &before = (*saved)[t], &go = g(reads[t]);
                std::fill(du.begin(), du.end(), 0);
                for (int h = 0; h < heads; ++h) {
                    const float *S = before.data() + size_t(h) * e * e;
                    float *G = dS.data() + size_t(h) * e * e;
                    const float *q = u.data() + h * e, *key = u.data() + d + h * e, *v = u.data() + 2 * d + h * e;
                    float beta = 1 / (1 + std::exp(-u[3 * d + h])), dbeta = 0;
                    std::fill(dk.begin(), dk.end(), 0);
                    std::fill(dq.begin(), dq.end(), 0);
                    // Write: G is dL/dS_t; diff = v - S_{t-1} k.
                    for (int i = 0; i < e; ++i) {
                        diff[i] = v[i] - dot(S + i * e, key, e);
                        float gd = dot(G + i * e, key, e);
                        dbeta += gd * diff[i];
                        float ddiff = beta * gd;
                        du[2 * d + h * e + i] += ddiff;
                        for (int j = 0; j < e; ++j) {
                            dk[j] += beta * G[i * e + j] * diff[i] - S[i * e + j] * ddiff;
                            G[i * e + j] -= ddiff * key[j];
                        }
                    }
                    // Read: o = S_{t-1} q.
                    for (int i = 0; i < e; ++i) {
                        float gi = go[h * e + i];
                        for (int j = 0; j < e; ++j) {
                            dq[j] += S[i * e + j] * gi;
                            G[i * e + j] += gi * q[j];
                        }
                    }
                    du[3 * d + h] = dbeta * beta * (1 - beta);
                    // Unit-length projection.
                    for (int part = 0; part < 2; ++part) {
                        const float *unit = part ? key : q;
                        const V &grad = part ? dk : dq;
                        float r = (*norms)[t][2 * h + part], inner = dot(grad.data(), unit, e);
                        for (int j = 0; j < e; ++j)
                            du[part * d + h * e + j] = (grad[j] - unit[j] * inner) / r;
                    }
                }
                // Rebuild the projection input gradient; v entries are accumulated above.
                pre = du;
                dense_backward(wp, x(inputs[t]).data(), pre.data(), g(inputs[t]).data(), d, width);
            }
        });
        return reads;
    }
    // One contiguous history per position: z0, tanh0, z1, tanh1, ...
    // Retained across blocks. Only the actual iteration count is replayed.
    V history;
    IDs steps;
    IDs solve_block(const IDs &inputs, int bias) {
        const int n = inputs.size();
        const size_t stride = size_t(2 * c.hi + 1) * d;
        history.resize(stride * n);
        if (accelerated())
            mixing.resize(n * c.hi);
        steps.resize(n);
        IDs outputs(n);
        for (auto &id : outputs)
            id = allocate(d);
        const float *weights = p[2].cache.data(), *offset = x(bias).data();
#ifdef _OPENMP
#pragma omp parallel if (c.parallel && n >= 16)
#endif
        {
            V delta(d);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int t = 0; t < n; ++t) {
                const float *a = x(inputs[t]).data();
                float *z = history.data() + t * stride;
                std::copy_n(a, d, z);
                for (int i = 1; i <= c.hi; ++i) {
                    float *v = z + d, *next = v + d;
                    for (int j = 0; j < d; ++j) {
                        v[j] = std::tanh((dot(weights + j * d, z, d) + a[j]) + offset[j]);
                        next[j] = .65f * z[j] + .35f * v[j];
                        delta[j] = next[j] - z[j];
                    }
                    if (accelerated()) {
                        auto &mix = mixing[t * c.hi + i - 1];
                        mix = {};
                        mix.solve(z, d, i - 1, c.arch);
                        mix.forward(z, d, next);
                        for (int j = 0; j < d; ++j) {
                            // Compare like-for-like residuals at the original damping factor.
                            delta[j] = .35f * (v[j] - z[j]);
                        }
                    }
                    steps[t] = i;
                    bool done = i >= c.lo && norm(delta) < c.tol * (std::sqrt(dot(z, z, d)) + 1e-8f);
                    z = next;
                    if (done)
                        break;
                }
                std::copy_n(z, d, x(outputs[t]).data());
            }
        }
        iterations = std::accumulate(steps.begin(), steps.end(), iterations);
        ops.emplace_back([this, inputs, outputs, bias, stride, n] {
            if (accelerated()) {
                research::solver_backward(*this, inputs, outputs, bias, stride, mixing);
                return;
            }
            V grad(d), prev(d), pre(d);
            // Shared weight and bias gradients follow the original reverse tape order.
            for (int t = n - 1; t >= 0; --t) {
                grad = g(outputs[t]);
                float *ga = g(inputs[t]).data(), *gb = g(bias).data();
                for (int i = steps[t] - 1; i >= 0; --i) {
                    const float *z = history.data() + t * stride + 2 * i * d;
                    const float *v = z + d;
                    // The first iterate aliases the input, including its accumulated gradient.
                    float *gz = i ? prev.data() : ga;
                    for (int j = 0; j < d; ++j) {
                        if (i)
                            gz[j] = .65f * grad[j];
                        else
                            gz[j] += .65f * grad[j];
                        pre[j] = (.35f * grad[j]) * (1 - v[j] * v[j]);
                        gb[j] += pre[j];
                        ga[j] += pre[j];
                    }
                    dense_backward(p[2], z, pre.data(), gz, d, d);
                    grad.swap(prev);
                }
            }
        });
        return outputs;
    }

    IDs project(const IDs &input) {
        IDs out(input.size());
        for (auto &id : out)
            id = allocate(256);
        const float *w = p[1].cache.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (c.parallel && input.size() >= 32)
#endif
        for (int t = 0; t < int(input.size()); ++t) {
            const float *src = x(input[t]).data();
            float *dst = x(out[t]).data();
            for (int i = 0; i < 256; ++i)
                dst[i] = dot(w + i * d, src, d);
        }
        ops.emplace_back([this, input, out] {
            for (int t = int(input.size()) - 1; t >= 0; --t)
                dense_backward(p[1], x(input[t]).data(), g(out[t]).data(), g(input[t]).data(), d, 256);
        });
        return out;
    }
    void refine(IDs &y, int step, int offset = 0) {
        if (!step)
            return;
        // Each destination has one distinct predecessor at this resolution.
        IDs src, old, out;
        for (int t = step + offset; t < int(y.size()); t += 2 * step) {
            src.push_back(y[t - step]);
            old.push_back(y[t]);
            y[t] = allocate(d);
            out.push_back(y[t]);
        }
        int count = out.size();
        std::vector<V> values(count, V(d));
#ifdef _OPENMP
#pragma omp parallel for if (count >= 32 && c.parallel)
#endif
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < d; ++j) {
                float v = std::tanh(dot(&p[3].cache[j * d], x(src[i]).data(), d));
                values[i][j] = v;
                x(out[i])[j] = (1 - c.beta) * x(old[i])[j] + c.beta * v;
            }
        }
        ops.emplace_back([=, values = std::move(values)] {
            V grad(d);
            for (int i = 0; i < count; ++i) {
                for (int j = 0; j < d; ++j) {
                    float u = g(out[i])[j], v = values[i][j];
                    g(old[i])[j] += (1 - c.beta) * u;
                    grad[j] = u * c.beta * (1 - v * v);
                }
                dense_backward(p[3], x(src[i]).data(), grad.data(), g(src[i]).data(), d, d);
            }
        });
        refine(y, step / 2, offset);
    }
    using Bank = std::vector<std::pair<float, int>>;
    int mix(int a, int current, int previous, Bank &bank, research::AnchorUtility *utility = nullptr) {
        if (utility)
            utility->observe(x(a));
        const V &prev = x(previous);
        if (c.anchors) {
            V diff = x(a);
            for (int j = 0; j < d; ++j)
                diff[j] -= prev[j];
            float denom = norm(prev) + (c.symmetric ? norm(x(a)) : 0.f);
            float score = norm(diff) / (denom + 1e-6f);
            if (c.static_keys && !utility && int(bank.size()) == c.anchors)
                bank.pop_back();
            if (!c.static_keys && c.anchor_tau > 0) {
                float age = std::exp(-1.f / c.anchor_tau);
                for (auto &entry : bank)
                    entry.first *= age;
            }
            bool accept = true;
            if (int(bank.size()) == c.anchors) {
                if (utility) {
                    int index = utility->victim(bank, score, c.arch.exploration,
                                                measuring ? &counters : nullptr);
                    if (index < 0)
                        accept = false;
                    else {
                        bank.erase(bank.begin() + index);
                        utility->meta.erase(utility->meta.begin() + index);
                        if (measuring)
                            ++replaced;
                    }
                } else {
                    auto low = std::min_element(bank.begin(), bank.end());
                    if (score < low->first)
                        accept = false;
                    else {
                        bank.erase(low);
                        if (measuring)
                            ++replaced;
                    }
                }
            }
            if (accept) {
                if (utility)
                    utility->meta.emplace_back();
                int key = c.context_gain ? add(a, previous, 1, c.context_gain) : a;
                bank.emplace_back(score, key);
            }
        }
        if (utility)
            utility->query(*this, bank, x(a));
        IDs keys;
        for (auto k : bank)
            keys.push_back(k.second);
        int h = add(current, a, 1, .5f);
        // Same derivative as addition. FP16 uses straight-through rounding.
        if (c.reduced()) {
            for (int j = 0; j < d; ++j)
                x(h)[j] = round_operand(x(current)[j], c.math) + round_operand(.5f * x(a)[j], c.math);
        } else if (c.logarithmic())
            for (int j = 0; j < d; ++j) {
                float u = x(current)[j], v = .5f * x(a)[j];
#ifdef __FLT16_MANT_DIG__
                if (c.math == Math::Log16)
                    x(h)[j] = Signed<_Float16>(u).plus(Signed<_Float16>(v));
                else
#endif
                    x(h)[j] = Signed<float>(u).plus(Signed<float>(v));
            }
        if (!keys.empty())
            h = add(h, attend(a, keys, keys, true));
        return h;
    }
    // Base additions after the anchors: byte-shift, RMS norm, then the associative read.
    int finish(int h, int last, int read) {
        if (shifting() && last >= 0)
            h = add(h, row(p[shift_p], last, d));
        if (c.state_norm)
            h = rms_norm(h);
        if (read >= 0)
            h = add(h, linear(p[assoc_p + 1], read));
        return h;
    }
    IDs full(const IDs &input, State &state, std::string_view bytes) {
        int initial = put(state.h);
        auto states = recurrence(input, state.h);
        IDs reads = associative() ? associate(input, state.assoc) : IDs(input.size(), -1);
        std::vector<std::pair<float, int>> bank;
        for (auto &k : state.keys)
            bank.emplace_back(k.first, put(k.second));
        int bias = row(p[4], 0, d);
        IDs y;
        int err = -1;
        for (size_t t = 0; t < input.size(); ++t) {
            int a = input[t];
            int prev = t ? states[t - 1] : initial;
            int current = state.memory.features(*this, a, states[t], prev, err, c.arch,
                                                measuring ? &counters : nullptr);
            int h = mix(a, current, prev, bank,
                        c.arch.on(research::Utility) ? &state.memory.utility : nullptr);
            y.push_back(finish(h, t ? uint8_t(bytes[t - 1]) : state.last, reads[t]));
        }
        state.last = uint8_t(bytes.back());
        state.h = x(states.back());
        state.keys.clear();
        for (auto k : bank)
            state.keys.emplace_back(k.first, x(k.second));
        if (c.hi)
            y = solve_block(y, bias);
        if (c.arch.on(research::Grid))
            for (size_t t = 0; t < y.size(); ++t)
                state.memory.grid.step(x(t ? states[t - 1] : initial), x(states[t]), x(y[t]),
                                       c.arch.threshold, c.levels, measuring ? &counters : nullptr);
        if (c.levels) {
            int step = 1 << (c.levels - 1);
            IDs shifted;
            if (c.overlap)
                shifted = y;
            refine(y, step);
            if (c.overlap) {
                refine(shifted, step, 1);
                for (size_t t = 2; t < y.size(); ++t)
                    y[t] = add(y[t], shifted[t], .5f, .5f);
            }
        }
        return y;
    }
    IDs control(const IDs &input, State &state) {
        IDs out, keys, vals;
        int h = put(state.h);
        for (int a : input) {
            if (c.kind == "transformer") {
                V pos(d);
                for (int j = 0; j < d; ++j)
                    pos[j] = .1f * std::sin(out.size() / std::pow(10000., 2 * (j / 2) / double(d)) +
                                            (j % 2) * 1.57079633);
                a = add(a, put(pos));
                keys.push_back(linear(p[3], a));
                vals.push_back(linear(p[4], a));
                h = add(a, linear(p[5], attend(linear(p[2], a), keys, vals, false)));
                h = add(h, linear(p[7], act(linear(p[6], h))));
            } else if (c.kind == "gru") {
                int r = act(add(linear(p[2], a), linear(p[3], h)), true);
                int z = act(add(linear(p[4], a), linear(p[5], h)), true);
                int v = act(add(linear(p[6], a), linear(p[7], mul(r, h))));
                h = add(v, mul(z, add(h, v, 1, -1)));
            } else
                h = act(add(linear(p[2], a), linear(p[3], h)));
            out.push_back(h);
        }
        state.h = x(h);
        return out;
    }
    IDs forward(std::string_view bytes, State &state) {
        if (bytes.empty())
            throw std::invalid_argument("empty block");
        reset();
        IDs inputs;
        for (unsigned char ch : bytes)
            inputs.push_back(row(p[0], ch, d));
        if (c.kind == "hlrc" && convolving())
            inputs = convolve(inputs, state.past);
        auto y = c.kind == "hlrc" ? full(inputs, state, bytes) : control(inputs, state);
        return project(y);
    }
    double block(std::string_view bytes, State &state, bool train) {
        if (bytes.size() < 2)
            throw std::invalid_argument("short block");
        auto logits = forward(bytes.substr(0, bytes.size() - 1), state);
        double loss = 0;
        for (size_t t = 0; t < logits.size(); ++t) {
            int u = logits[t], target = uint8_t(bytes[t + 1]);
            float m = *std::max_element(x(u).begin(), x(u).end());
            double sum = 0;
            for (int i = 0; i < 256; ++i)
                sum += (g(u)[i] = std::exp(x(u)[i] - m));
            double ce = m - x(u)[target] + std::log(sum);
            loss += ce;
            if (measuring) {
                phase_loss[t % 16] += ce;
                ++phase_count[t % 16];
            }
            for (float &z : g(u))
                z /= sum;
            g(u)[target] -= 1;
        }
        if (!std::isfinite(loss))
            throw std::runtime_error("nonfinite loss");
        if (train)
            back();
        return loss;
    }
    double epoch(std::string_view data, int len, int batch, float lr, bool train,
                 hlrc::Progress *progress = nullptr, int block_stride = 0) {
        if (data.size() < 2 || len < 1 || batch < 1 || block_stride < 0)
            throw std::invalid_argument("epoch dimensions");
        measuring = diagnostics;
        if (measuring)
            begin_stats();
        State state(d);
        double loss = 0;
        size_t tokens = 0, total = 0;
        // Overlapping blocks revisit bytes, so each one starts from a clean state.
        const bool overlapping = block_stride && block_stride < len;
        const size_t hop = overlapping ? block_stride : len;
        for (size_t i = 0, n = 0, end = 0; end < data.size(); i += hop) {
            if (!c.carry || overlapping)
                state = State(d);
            auto chunk = data.substr(i, size_t(len) + 1);
            end = i + chunk.size();
            loss += block(chunk, state, train);
            if (measuring && c.kind == "hlrc" && c.hi) {
                size_t stride = size_t(2 * c.hi + 1) * d;
                positions += steps.size();
                for (size_t t = 0; t < steps.size(); ++t) {
                    const float *z = history.data() + t * stride + 2 * (steps[t] - 1) * d;
                    double change = 0, base = 0;
                    for (int j = 0; j < d; ++j) {
                        double diff = accelerated() ? .35f * (z[j + d] - z[j]) : z[j + 2 * d] - z[j];
                        change += diff * diff;
                        base += double(z[j]) * z[j];
                    }
                    double r = std::sqrt(change) / (std::sqrt(base) + 1e-8);
                    residual += r;
                    converged += r < c.tol;
                    total_steps += steps[t];
                    activations += size_t(steps[t]) * d;
                    for (int i = 0; i < steps[t]; ++i)
                        for (int j = 0; j < d; ++j)
                            saturated += std::abs(history[t * stride + (2 * i + 1) * d + j]) >= .99f;
                }
            }
            tokens += chunk.size() - 1;
            total += chunk.size() - 1;
            if (train && (++n == size_t(batch) || end == data.size())) {
                update(lr, tokens);
                tokens = n = 0;
            }
            if (progress)
                progress->report(end - 1, loss / total);
        }
        measuring = false;
        return loss / total;
    }
    // Streaming inclusive prefix scan. Keep the same merge order as scan(), including
    // its initial-state leaf and binary reduction tree, to avoid changing sampling.
    struct DecodeCache {
        State state;
        int pos = 0;
        // tree holds subtree sums and their decay products.
        std::vector<V> tree, product, prefix, grid[2];
        explicit DecodeCache(int d) : state(d) {}
    };
    V incremental(uint8_t byte, int len, DecodeCache &cache) {
        if (cache.pos == len) {
            cache.pos = 0;
            if (!c.carry)
                cache.state = State(d);
            cache.grid[0].clear();
            cache.grid[1].clear();
        }
        int t = cache.pos++;
        auto &state = cache.state;
        reset();
        int a = row(p[0], byte, d);
        if (convolving())
            a = convolve({a}, state.past).front();
        int previous = put(state.h);
        V lam = decay;
        if (selective())
            gate(x(a).data(), decay_logits(), lam);
        V b(d), factor = lam;
        for (int j = 0; j < d; ++j) {
            b[j] = (1 - lam[j]) * x(a)[j];
            if (!c.parallel || !t)
                b[j] += lam[j] * state.h[j];
        }
        if (c.parallel) {
            int level = 0, n = t + 1;
            while (!(n & 1)) {
                for (int j = 0; j < d; ++j) {
                    b[j] += factor[j] * cache.tree[level][j];
                    factor[j] *= cache.product[level][j];
                }
                ++level;
                n >>= 1;
            }
            if (int(cache.tree.size()) <= level) {
                cache.tree.resize(level + 1);
                cache.product.resize(level + 1);
                cache.prefix.resize(level + 1);
            }
            cache.tree[level] = b;
            cache.product[level] = factor;
            if (n > 1) {
                int k = level + 1;
                for (int rest = n - 1; !(rest & 2); rest >>= 1)
                    ++k;
                for (int j = 0; j < d; ++j)
                    b[j] += factor[j] * cache.prefix[k][j];
            }
            cache.prefix[level] = b;
        }
        rotation.step(state.h, x(a), lam, b);
        state.h = b;
        Bank bank;
        for (auto &k : state.keys)
            bank.emplace_back(k.first, put(k.second));
        int err = -1;
        int current = state.memory.features(*this, a, put(b), previous, err, c.arch, nullptr);
        int h = mix(a, current, previous, bank,
                    c.arch.on(research::Utility) ? &state.memory.utility : nullptr);
        h = finish(h, state.last, associative() ? associate({a}, state.assoc).front() : -1);
        state.last = byte;
        state.keys.clear();
        for (auto k : bank)
            state.keys.emplace_back(k.first, x(k.second));
        int z = solve_block({h}, row(p[4], 0, d)).front();
        if (c.arch.on(research::Grid))
            state.memory.grid.step(x(previous), b, x(z), c.arch.threshold, c.levels, nullptr);
        V result = x(z);
        if (c.levels) {
            auto grid_step = [&](int offset) {
                auto &grid = cache.grid[offset];
                int local = t - offset;
                V val = x(z);
                if (local > 0) {
                    int stride = local & -local;
                    if (stride < (1 << c.levels)) {
                        const V &src = grid[t - stride];
                        for (int j = 0; j < d; ++j)
                            val[j] = (1 - c.beta) * val[j] +
                                     c.beta * std::tanh(dot(&p[3].cache[j * d], src.data(), d));
                    }
                }
                grid.push_back(val);
                return val;
            };
            result = grid_step(0);
            if (c.overlap) {
                auto shifted = grid_step(1);
                if (t >= 2)
                    for (int j = 0; j < d; ++j)
                        result[j] = .5f * result[j] + .5f * shifted[j];
            }
        }
        return x(linear(p[1], put(result)));
    }
    bool use_cache = true;
    std::string generate(std::string prompt, int len, int count, std::mt19937 &rng) {
        if (len < 1)
            throw std::invalid_argument("context length");
        State state(d);
        std::string context = prompt.empty() ? std::string(1, '\0') : prompt;
        if (c.kind == "hlrc" && use_cache && count > 0) {
            DecodeCache cache(d);
            V logits;
            for (unsigned char byte : context)
                logits = incremental(byte, len, cache);
            for (int i = 0; i < count; ++i) {
                auto byte = uint8_t(sampling.sample(logits, rng));
                prompt += char(byte);
                if (i + 1 < count)
                    logits = incremental(byte, len, cache);
            }
            return prompt;
        }
        size_t start = 0;
        for (int i = 0; i < count; ++i) {
            while (context.size() - start > size_t(len)) {
                if (c.carry)
                    forward(std::string_view(context).substr(start, len), state);
                start += len;
            }
            State tmp = state;
            int u = forward(std::string_view(context).substr(start), tmp).back();
            char ch = char(sampling.sample(x(u), rng));
            context += ch;
            prompt += ch;
        }
        return prompt;
    }
    void weights(const std::string &path, int len, bool load, int batch = 64, float lr = .05f,
                 uint64_t epochs = 0, Plateau schedule = {}, bool compact = false) {
        if (load) {
            std::ifstream f(path, std::ios::binary);
            auto h = ModelHeader::read(f);
            const auto &a = h.config;
            if (h.length != len || a.kind != c.kind || a.d != d || a.anchors != c.anchors ||
                a.levels != c.levels || a.lo != c.lo || a.hi != c.hi || a.tol != c.tol ||
                a.beta != c.beta || a.multi != c.multi || a.static_keys != c.static_keys ||
                a.carry != c.carry || a.fast != c.fast || a.overlap != c.overlap ||
                a.learn_decay != c.learn_decay || a.context_gain != c.context_gain ||
                a.symmetric != c.symmetric || a.anchor_tau != c.anchor_tau || a.conv != c.conv ||
                a.state_norm != c.state_norm || a.selective != c.selective || a.max_tau != c.max_tau ||
                tensor_sizes(a) != tensor_sizes(c))
                throw std::runtime_error("incompatible weights/config");
            auto tmp = p;
            for (auto &v : tmp) {
                if (a.weight_bits != 32) {
                    quant::read(f, v.w, a.weight_bits);
                    continue;
                }
                if (!f.read(reinterpret_cast<char *>(v.w.data()), v.w.size() * sizeof(float)) ||
                    !std::all_of(v.w.begin(), v.w.end(), [](float z) { return std::isfinite(z); }))
                    throw std::runtime_error("corrupt weights");
            }
            for (auto &v : tmp) {
                v.first.clear();
                v.second.clear();
                for (int i = 0; !h.compact && i < h.opt.buffers(); ++i) {
                    auto &buf = i ? v.second : v.first;
                    buf.resize(v.w.size());
                    if (!f.read(reinterpret_cast<char *>(buf.data()), buf.size() * sizeof(float)) ||
                        !std::all_of(buf.begin(), buf.end(), [&](float z) {
                            return std::isfinite(z) &&
                                   (!(i || h.opt.method == Optimizer::RMSProp) || z >= 0);
                        }))
                        throw std::runtime_error("corrupt optimizer state");
                }
            }
            if (f.peek() != EOF)
                throw std::runtime_error("trailing weights");
            p.swap(tmp);
            opt = h.opt;
            training = h.training;
            for (auto &v : p)
                v.refresh(c);
            refresh_decay();
        } else {
            std::ofstream f(path, std::ios::binary);
            f.exceptions(std::ios::badbit | std::ios::failbit);
            ModelHeader header{c, len, batch, lr, epochs, schedule, opt, training};
            header.compact = compact;
            if (compact)
                header.opt.step = 0;
            header.write(f);
            for (auto &v : p)
                if (c.weight_bits != 32)
                    quant::encode(v.w, c.weight_bits, &f, nullptr);
                else
                    f.write(reinterpret_cast<char *>(v.w.data()), v.w.size() * sizeof(float));
            for (auto &v : p)
                for (int i = 0; !compact && i < opt.buffers(); ++i) {
                    auto &buf = i ? v.second : v.first;
                    buf.resize(v.w.size());
                    f.write(reinterpret_cast<const char *>(buf.data()), buf.size() * sizeof(float));
                }
            f.close();
        }
    }
    size_t capacity_bytes() const {
        size_t n = 0;
        for (auto &v : p)
            n += v.w.capacity() + v.g.capacity() + v.cache.capacity() + v.first.capacity() +
                 v.second.capacity();
        for (auto &v : nodes)
            n += v.x.capacity() + v.g.capacity();
        return mixing.capacity() * sizeof(research::Mixing) + (n + history.capacity()) * sizeof(float) +
               steps.capacity() * sizeof(int);
    }
};

} // namespace modern
#include "architecture/experiment.hpp"
namespace modern {
inline int run(int argc, char **argv) {
    research::Plan plan;
    Config c;
    Plateau schedule;
    Sampling sampling;
    Optimizer opt;
    std::string output;
    bool diagnostics = false, ablate = false, eval_only = false;
    std::map<std::string, std::string> architecture;
    std::string best_path;
    Training training;
    bool save_best = false, stop = false, baseline = false, use_cache = true;
    int stop_after = 10, init_seed = 42;
    std::string validation_path;
    double validation_split = 0.10;
    bool compare = false, explicit_path = false, info = false;
    std::set<std::string> options;
    std::vector<char *> args{argv[0]};
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::invalid_argument(k);
            return argv[i];
        };
        auto numeric = [&](auto &dst) {
            std::string s = value();
            size_t used = 0;
            if constexpr (std::is_same_v<decltype(dst), int &>)
                dst = std::stoi(s, &used);
            else
                dst = std::stof(s, &used);
            if (used != s.size() || !std::isfinite(dst))
                throw std::invalid_argument(k);
        };
        if (k.size() > 2 && research::option(k.substr(2)) && options.count(k))
            throw std::invalid_argument("duplicate architecture option " + k);
        if (k == "--math" && options.count(k))
            throw std::invalid_argument("duplicate --math");
        options.insert(k);
        if (k.size() > 2 && research::option(k.substr(2)))
            architecture[k.substr(2)] = value();
        else if (k == "--experiment")
            plan.enabled = true;
        else if (k == "--seeds")
            plan.seeds = value();
        else if (k == "--suite")
            plan.suite = value();
        else if (k == "--symmetric")
            c.symmetric = true;
        else if (k == "--overlap")
            c.overlap = true;
        else if (k == "--learn-decay")
            c.learn_decay = true;
        else if (k == "--anchor-tau")
            numeric(c.anchor_tau);
        else if (k == "--context-gain")
            numeric(c.context_gain);
        else if (k == "--fast-channels")
            numeric(c.fast);
        else if (k == "--init-seed")
            numeric(init_seed);
        else if (k == "--conv-width")
            numeric(c.conv);
        else if (k == "--max-tau")
            numeric(c.max_tau);
        else if (k == "--state-norm" || k == "--selective-decay") {
            auto v = value();
            if (v != "true" && v != "false" && v != "1" && v != "0")
                throw std::invalid_argument(k + " expects true or false");
            (k == "--state-norm" ? c.state_norm : c.selective) = v == "true" || v == "1";
        }
        else if (k == "--save-best")
            save_best = true;
        else if (k == "--best-weights")
            best_path = value();
        else if (k == "--clip-norm")
            numeric(training.clip);
        else if (k == "--warmup-steps")
            numeric(training.warmup);
        else if (k == "--early-stopping")
            stop = true;
        else if (k == "--early-stopping-patience")
            numeric(stop_after);
        else if (k == "--ngrams")
            baseline = true;
        else if (k == "--no-cache")
            use_cache = false;
        else if (k == "--evaluate")
            eval_only = true;
        else if (k == "--optimizer")
            opt.select(value());
        else if (k == "--weight-decay")
            numeric(opt.decay);
        else if (k == "--norm-bound") {
            auto mode = value();
            if (mode != "classic" && mode != "gram")
                throw std::invalid_argument("expected classic or gram");
            opt.tight = mode == "gram";
        } else if (k == "--diagnostics")
            diagnostics = true;
        else if (k == "--ablate")
            ablate = true;
        else if (k == "--temperature")
            numeric(sampling.temperature);
        else if (k == "--top-k")
            numeric(sampling.top_k);
        else if (k == "--top-p")
            numeric(sampling.top_p);
        else if (k == "--seed")
            numeric(sampling.seed);
        else if (k == "--lr-scheduler") {
            auto mode = value();
            if (mode != "plateau" && mode != "off")
                throw std::invalid_argument("lr-scheduler must be plateau or off");
            schedule.enabled = mode == "plateau";
        } else if (k == "--lr-patience")
            numeric(schedule.patience);
        else if (k == "--lr-factor")
            numeric(schedule.factor);
        else if (k == "--lr-min-delta")
            numeric(schedule.delta);
        else if (k == "--min-lr")
            numeric(schedule.floor);
        else if (k == "--validation-file") {
            validation_path = value();
            if (validation_path.empty())
                throw std::invalid_argument("empty validation path");
        } else if (k == "--validation-split") {
            auto fraction = value();
            size_t used = 0;
            validation_split = std::stod(fraction, &used);
            if (used != fraction.size() || !(validation_split >= 0 && validation_split < 1))
                throw std::invalid_argument("validation-split must be in [0, 1)");
        } else if (k == "--info")
            info = true;
        else if (k == "--compare")
            compare = true;
        else if (k == "--model")
            c.kind = value();
        else if (k == "--weight-type")
            c.weight_bits = quant::parse(value());
        else if (k == "--output")
            output = value();
        else if (k == "--math")
            c.math = parse_math(value());
        else if (k == "--serial")
            c.parallel = false;
        else if (k == "--reset")
            c.carry = false;
        else if (k == "--single-scale")
            c.multi = false;
        else if (k == "--static")
            c.static_keys = true;
        else if (k == "--levels")
            numeric(c.levels);
        else if (k == "--anchors")
            numeric(c.anchors);
        else if (k == "--min-iters")
            numeric(c.lo);
        else if (k == "--max-iters")
            numeric(c.hi);
        else if (k == "--tol")
            numeric(c.tol);
        else if (k == "--beta")
            numeric(c.beta);
        else if (k == "--threads")
            numeric(c.threads);
        else {
            args.push_back(argv[i]);
            if (k == "--weights")
                explicit_path = true;
            if (k != "--load-weights") {
                value();
                args.push_back(argv[i]);
            }
        }
    }
    const Math requested = c.math;
    const int target_bits = c.weight_bits;
    auto cfg = hlrc::parse_cli(args.size(), args.data());
    if (options.count("--output") && (output.empty() || !cfg.load_weights || info || eval_only ||
                                      options.count("--epochs") || !options.count("--weight-type")))
        throw std::invalid_argument("use quantize with --output and --weight-type");
    sampling.validate();
    opt.validate();
    auto initial_lr = [](int method) {
        return method >= Optimizer::Adam      ? .01f
               : method == Optimizer::RMSProp ? .001f
               : method == Optimizer::Momentum ? .01f
                                               : .05f;
    };
    if (!options.count("--lr"))
        cfg.lr = initial_lr(opt.method);
    uint64_t previous = 0;
    if (info || cfg.load_weights) {
        if (compare)
            throw std::invalid_argument("cannot compare a checkpoint");
        if (!explicit_path)
            cfg.weights_path = c.kind + "_v2.bin";
        explicit_path = true;
        std::ifstream file(cfg.weights_path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open " + cfg.weights_path);
        auto h = ModelHeader::read(file);
        h.show();
        if (info)
            return 0;
        auto &saved = h.config;
        auto check = [&](const char *key, auto supplied, auto stored) {
            if (options.count(key) && supplied != stored)
                throw std::invalid_argument(std::string("checkpoint conflicts with ") + key);
        };
        check("--dim", cfg.dim, saved.d);
        check("--seq-len", cfg.seq_len, h.length);
        check("--model", c.kind, saved.kind);
        check("--anchors", c.anchors, saved.anchors);
        check("--levels", c.levels, saved.levels);
        check("--min-iters", c.lo, saved.lo);
        check("--max-iters", c.hi, saved.hi);
        check("--tol", c.tol, saved.tol);
        check("--beta", c.beta, saved.beta);
        check("--single-scale", c.multi, saved.multi);
        check("--reset", c.carry, saved.carry);
        check("--static", c.static_keys, saved.static_keys);
        if (options.count("--threads"))
            saved.threads = c.threads;
        if (options.count("--serial"))
            saved.parallel = false;
        if (!options.count("--batch-size"))
            cfg.batch_size = h.batch;
        if (!options.count("--lr"))
            cfg.lr = h.lr;
        if (cfg.corpus_path.empty() && !options.count("--epochs"))
            cfg.epochs = 0;
        if (!options.count("--optimizer"))
            opt.method = h.opt.method;
        if (!options.count("--norm-bound"))
            opt.tight = h.opt.tight;
        if (!options.count("--weight-decay"))
            opt.decay = h.opt.decay;
        bool changed = opt.method != h.opt.method;
        if (changed && !options.count("--lr"))
            cfg.lr = initial_lr(opt.method);
        const auto &old = h.schedule;
        if (!options.count("--lr-scheduler"))
            schedule.enabled = old.enabled;
        if (!options.count("--lr-patience"))
            schedule.patience = old.patience;
        if (!options.count("--lr-factor"))
            schedule.factor = old.factor;
        if (!options.count("--lr-min-delta"))
            schedule.delta = old.delta;
        if (!options.count("--min-lr"))
            schedule.floor = old.floor;
        if (!changed && opt.tight == h.opt.tight && opt.decay == h.opt.decay &&
            schedule.enabled == old.enabled && schedule.patience == old.patience &&
            schedule.delta == old.delta && schedule.factor == old.factor &&
            schedule.floor == old.floor && cfg.lr == h.lr)
            schedule = old;
        check("--symmetric", c.symmetric, saved.symmetric);
        check("--overlap", c.overlap, saved.overlap);
        check("--learn-decay", c.learn_decay, saved.learn_decay);
        check("--fast-channels", c.fast, saved.fast);
        check("--anchor-tau", c.anchor_tau, saved.anchor_tau);
        check("--context-gain", c.context_gain, saved.context_gain);
        check("--conv-width", c.conv, saved.conv);
        check("--state-norm", c.state_norm, saved.state_norm);
        check("--selective-decay", c.selective, saved.selective);
        check("--max-tau", c.max_tau, saved.max_tau);
        if (!options.count("--clip-norm"))
            training.clip = h.training.clip;
        if (!options.count("--warmup-steps"))
            training.warmup = h.training.warmup;
        if (!changed && training.warmup == h.training.warmup)
            training.warmed = h.training.warmed;
        if (stop && !options.count("--early-stopping-patience") && h.training.patience)
            stop_after = h.training.patience;
        training.stale = h.training.stale;
        training.dataset = h.training.dataset;
        training.best = h.training.best;
        previous = h.epochs;
        if (previous > UINT64_MAX - uint64_t(cfg.epochs))
            throw std::invalid_argument("epoch overflow");
        c = saved;
        if (options.count("--weight-type") && target_bits != saved.weight_bits) {
            c.weight_bits = target_bits;
            std::cout << "active_weight_type=" << quant::name(target_bits) << std::endl;
        }
        if (h.compact && cfg.epochs && !eval_only)
            std::cerr << "Compact weights: optimizer moments restart from zero.\n";
        // All modes share FP32 master weights. Select before building the working cache.
        if (options.count("--math") && c.math != requested) {
            c.math = requested;
            std::cout << "active_math=" << math_name(requested) << '\n';
        }
        cfg.dim = c.d;
        cfg.seq_len = h.length;
    }
    const unsigned stored = c.arch.mask;
    c.arch.apply(architecture);
    if (cfg.load_weights && ((c.arch.mask ^ stored) & research::trainable))
        throw std::invalid_argument("associative-memory and byte-shift are fixed by the checkpoint");
    if (c.arch.on(research::Utility) && !c.anchors)
        throw std::invalid_argument("anchor-utility requires anchors");
    if (!plan.enabled && (options.count("--suite") || options.count("--seeds")))
        throw std::invalid_argument("--suite and --seeds require experiment");
    if (c.arch.mask && c.kind != "hlrc" && !compare)
        throw std::invalid_argument("research options require HLRC");
    schedule.validate();
    if (eval_only) {
        if (!cfg.load_weights || options.count("--epochs"))
            throw std::invalid_argument("evaluate requires weights and no epochs");
        cfg.epochs = 0;
    }
    if (stop_after < 1)
        throw std::invalid_argument("early-stopping-patience must be positive");
    training.patience = stop ? stop_after : 0;
    training.validate();
    bool inference = cfg.load_weights && !cfg.epochs && !eval_only;
    if (!compare && c.kind != "hlrc" && options.count("--math") && requested != Math::FP32)
        throw std::invalid_argument("only HLRC supports non-fp32 math");
    if (c.threads < 1 || c.threads > 256 || cfg.dim > 2048 || cfg.seq_len > 1048576 ||
        (compare && cfg.load_weights))
        throw std::invalid_argument("invalid modern options");
#ifdef _OPENMP
    omp_set_num_threads(c.threads);
#endif
    bool separate_eval = eval_only && !validation_path.empty() && !baseline;
    auto data = (inference || separate_eval) ? std::string{} : hlrc::read_file_bytes(cfg.corpus_path);
    if (!inference && !separate_eval && data.size() < (compare ? 20u : 2u))
        throw std::invalid_argument("missing or short corpus");
    c.d = cfg.dim;
    std::vector<std::string> kinds{c.kind};
    if (compare)
        kinds = {"hlrc", "rnn", "gru", "transformer"};
    std::string external;
    std::string_view all(data), validation;
    size_t split = data.size();
    if (!inference && !validation_path.empty()) {
        external = hlrc::read_file_bytes(validation_path);
        if (external.size() < 2 ||
            (!separate_eval && std::filesystem::equivalent(cfg.corpus_path, validation_path)) ||
            data == external)
            throw std::invalid_argument(
                "validation requires a separate readable file with at least two bytes");
        validation = external;
    } else if (!inference && validation_split > 0) {
        const size_t held = std::max<size_t>(2, size_t(data.size() * validation_split));
        if (held > data.size() - 2)
            throw std::invalid_argument("corpus too short for validation, use --validation-split 0");
        split -= held;
        validation = all.substr(split);
        if (cfg.load_weights)
            std::cerr << "Validation uses the corpus tail. If previously trained on it, "
                         "use --validation-file with unseen text.\n";
    }
    if (eval_only && validation.empty())
        throw std::invalid_argument("evaluate requires a validation split or file");
    if (!compare && !inference && !eval_only && schedule.enabled) {
        schedule.bind(validation);
        if (validation.empty())
            std::cerr << "No validation data: LR stays fixed.\n";
    }
    if (ablate && (validation.empty() || compare || c.kind != "hlrc"))
        throw std::invalid_argument("--ablate requires HLRC training with validation");
    if (compare && validation.empty())
        throw std::invalid_argument("compare requires validation data");
    if ((stop || save_best) && validation.empty()) {
        std::cerr << "No validation data. Skipping best weights and early stopping.\n";
        stop = save_best = false;
        training.patience = 0;
    }
    if (baseline) {
        if (validation.empty() || split < 2)
            throw std::invalid_argument("ngrams require train and validation data");
        ngrams(all.substr(0, split), validation);
    }
    if (plan.enabled)
        return research::experiment(plan, c, cfg, opt, training, schedule, all.substr(0, split),
                                    validation, diagnostics);
    if (!compare && !inference && !eval_only && (stop || save_best || training.best >= 0) &&
        !validation.empty()) {
        if (!schedule.enabled)
            schedule.bind(validation);
        if (training.dataset != schedule.dataset) {
            training.stale = 0;
            training.best = -1;
        }
    }
    for (auto kind : kinds) {
        c.kind = kind;
        std::mt19937 rng(init_seed);
        Config actual = c;
        if (kind != "hlrc")
            actual.arch = {};
        Model model(actual, rng, opt);
        model.diagnostics = diagnostics;
        model.use_cache = use_cache;
        model.sampling = sampling;
        std::string path = explicit_path ? cfg.weights_path : kind + "_v2.bin";
        if (!compare && !inference && !eval_only && std::filesystem::exists(path) &&
            std::filesystem::equivalent(path, cfg.corpus_path))
            throw std::invalid_argument("weights path points to corpus");
        if (!compare && !external.empty() && std::filesystem::exists(path) &&
            std::filesystem::equivalent(path, validation_path))
            throw std::invalid_argument("weights path points to validation file");
        if (cfg.load_weights)
            model.weights(path, cfg.seq_len, true);
        if (model.opt.method != opt.method) {
            for (auto &v : model.p) {
                v.first.clear();
                v.second.clear();
            }
            model.opt = opt;
        }
        model.opt.tight = opt.tight;
        model.opt.decay = opt.decay;
        model.training = training;
        if (!output.empty()) {
            if (std::filesystem::exists(std::filesystem::symlink_status(output)))
                throw std::invalid_argument("output already exists, choose a new path");
            model.weights(output, cfg.seq_len, false, cfg.batch_size, cfg.lr, previous, schedule, true);
            std::cout << "exported=" << output << " weight_type=" << quant::name(c.weight_bits)
                      << " bytes=" << std::filesystem::file_size(output) << '\n';
            return 0;
        }
        std::filesystem::path best = best_path;
        if (save_best) {
            namespace fs = std::filesystem;
            fs::path last(path);
            if (best.empty())
                best = last.parent_path() / (last.stem().string() + "_best.bin");
            for (const fs::path &other : {last, fs::path(cfg.corpus_path), fs::path(validation_path)}) {
                if (other.empty())
                    continue;
                if (fs::weakly_canonical(fs::absolute(best)) ==
                        fs::weakly_canonical(fs::absolute(other)) ||
                    (fs::exists(best) && fs::exists(other) && fs::equivalent(best, other)))
                    throw std::invalid_argument("best weights must have a separate path");
            }
        }
        if (actual.arch.mask || (!architecture.empty() && cfg.load_weights))
            std::cout << "active_architecture=" << actual.arch.label() << std::endl;
        int completed = 0;
        double seconds = 0;
        auto evaluate = [&]() {
            hlrc::Progress progress(kind + " validation", validation.size() - 1, false);
            return model.epoch(validation, cfg.seq_len, 1, 0, false, &progress);
        };
        for (int ep = 0; ep < cfg.epochs; ++ep) {
            hlrc::Progress progress(kind + " " + std::to_string(ep + 1) + "/" +
                                        std::to_string(cfg.epochs),
                                    split - 1, ep == 0);
            auto start = hlrc::Clock::now();
            double loss =
                model.epoch(all.substr(0, split), cfg.seq_len, cfg.batch_size, cfg.lr, true, &progress,
                            cfg.stride);
            ++completed;
            seconds += std::chrono::duration<double>(hlrc::Clock::now() - start).count();
            progress.clear();
            if (!compare) {
                std::ostringstream row;
                row << "epoch=" << ep + 1 << " loss=" << loss;
                float next_lr = cfg.lr;
                auto train_stats = diagnostics ? model.stats() : std::string{};
                bool improved = false;
                if (!validation.empty()) {
                    double val_loss = evaluate();
                    row << " val_loss=" << val_loss;
                    if (diagnostics)
                        row << " gap=" << val_loss - loss << " bpb=" << val_loss / std::log(2.)
                            << " ppl=" << std::exp(val_loss);
                    if (model.training.warmed >= model.training.warmup)
                        next_lr = schedule.next(val_loss, cfg.lr);
                    if (stop || save_best || model.training.best >= 0)
                        improved = model.training.observe(val_loss, schedule.dataset);
                    if (improved && save_best)
                        model.weights(best.string(), cfg.seq_len, false, cfg.batch_size, next_lr,
                                      previous + completed, schedule);
                }
                row << " lr=" << model.last_lr;
                if (next_lr != cfg.lr)
                    row << " next_lr=" << next_lr;
                if (diagnostics)
                    row << train_stats << (validation.empty() ? " train" : " val") << "_"
                        << model.phase_stats().substr(1);
                if (diagnostics)
                    row << " train_KiB_s="
                        << ((split - 1) * double(completed) / std::max(seconds, 1e-9) / 1024)
                        << " buffer_KiB=" << model.capacity_bytes() / 1024;
                if (improved && save_best)
                    row << " best_saved";
                bool halt = stop && model.training.stale >= stop_after;
                if (halt)
                    row << " early_stop";
                cfg.lr = next_lr;
                std::cout << row.str() << std::endl;
                if (halt)
                    break;
            }
        }
        size_t params = 0;
        for (auto &v : model.p)
            params += v.w.size();
        std::ostringstream summary;
        summary << kind << " params=" << params << " buffer_bytes=" << model.capacity_bytes()
                << " weight_type=" << quant::name(c.weight_bits)
                << " math=" << math_name(kind == "hlrc" ? model.c.math : Math::FP32)
                << " train_Bps=" << double(split ? split - 1 : 0) * completed / std::max(seconds, 1e-9);
        if (compare) {
            double loss = evaluate();
            std::cout << summary.str() << " val_loss=" << loss
                      << " validation_bits_per_byte=" << loss / std::log(2.) << '\n';
        } else {
            double reference_loss = 0;
            if (eval_only) {
                double loss = reference_loss = evaluate();
                if (diagnostics)
                    std::cout << model.stats() << model.phase_stats() << std::endl;
                std::cout << "val_loss=" << loss << " bits_per_byte=" << loss / std::log(2.)
                          << " perplexity=" << std::exp(loss) << std::endl;
            }
            if (ablate && (cfg.epochs || eval_only)) {
                // Evaluation only: fixed weights, fresh recurrent state for every pass.
                if (!eval_only)
                    reference_loss = evaluate();
                auto saved = model.c;
                auto scales = model.decay;
                auto report = [&](const std::string &label) {
                    double loss = evaluate();
                    std::cout << "ablation=" << label << " val_loss=" << loss
                              << " delta_val=" << loss - reference_loss << std::endl;
                    model.c = saved;
                    model.decay = scales;
                    model.rotation = research::Rotation(saved.arch.phase_dim(model.d));
                };
                for (size_t j = 0; j < research::names.size(); ++j) {
                    unsigned bit = 1u << j;
                    if (!(saved.arch.mask & bit))
                        continue;
                    model.c.arch.mask &= ~bit;
                    model.rotation = research::Rotation(model.c.arch.phase_dim(model.d));
                    report(std::string("no_") + research::names[j]);
                }
                if (saved.conv) {
                    model.c.conv = 0;
                    report("no_conv");
                }
                if (saved.selective) {
                    model.c.selective = false;
                    report("static_decay");
                }
                if (saved.state_norm) {
                    model.c.state_norm = false;
                    report("no_state_norm");
                }
                model.c.beta = .25f;
                report("beta_025");
                model.c.anchors = 0;
                report("no_anchors");
                model.c.levels = 0;
                model.c.arch.mask &= ~research::Grid;
                report("no_L4");
                model.c.hi = 0;
                report("no_L3");
                model.c.carry = false;
                report("reset_blocks");
                std::fill(model.decay.begin(), model.decay.end(), .85f);
                report("single_scale");
                // Score each target with the immediately preceding byte alone.
                // With a fresh state there are only 256 distinct inputs.
                std::vector<std::vector<double>> table(256);
                double loss = 0;
                for (size_t i = 0; i + 1 < validation.size(); ++i) {
                    auto &costs = table[uint8_t(validation[i])];
                    if (costs.empty()) {
                        State fresh(model.d);
                        int node = model.forward(validation.substr(i, 1), fresh).front();
                        const auto &logits = model.x(node);
                        float max = *std::max_element(logits.begin(), logits.end());
                        double sum = 0;
                        for (float z : logits)
                            sum += std::exp(z - max);
                        for (float z : logits)
                            costs.push_back(max - z + std::log(sum));
                    }
                    loss += costs[uint8_t(validation[i + 1])];
                }
                std::cout << "ablation=one_byte val_loss=" << loss / (validation.size() - 1)
                          << " delta_val=" << loss / (validation.size() - 1) - reference_loss
                          << std::endl;
            }
            if (eval_only)
                continue;
            if (cfg.epochs)
                model.weights(path, cfg.seq_len, false, cfg.batch_size, cfg.lr, previous + completed,
                              schedule);
            if (sampling.seed >= 0)
                rng.seed(sampling.seed);
            std::cout << summary.str() << "\n"
                      << model.generate(cfg.prompt, cfg.seq_len, cfg.gen_len, rng) << "\n";
        }
    }
    return 0;
}
} // namespace modern

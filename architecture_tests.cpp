#define main hlrc_program
#include "HLRC.cpp"
#undef main
#include <cassert>
using namespace modern;
void streaming(unsigned mask, bool parallel, bool carry) {
    Config c;
    c.d = 10;
    c.arch.mask = mask;
    c.arch.channels = 6;
    c.arch.history = parallel ? 2 : 3;
    c.parallel = parallel;
    c.hi = 8;
    c.learn_decay = c.overlap = c.symmetric = true;
    c.fast = 2;
    c.carry = carry;
    c.context_gain = .25f;
    c.anchor_tau = 128;
    c.math = Math::FP32;
    std::mt19937 rng(72);
    Model model(c, rng);
    Model::DecodeCache cache(c.d);
    State state(c.d);
    for (int b = 0; b < 3; ++b) {
        if (!carry)
            state = State(c.d);
        std::string text;
        for (int i = 0; i < 23; ++i)
            text += char(rng() % 8);
        auto ids = model.forward(text, state);
        std::vector<V> logits;
        for (int id : ids)
            logits.push_back(model.x(id));
        for (int i = 0; i < 23; ++i) {
            auto actual = model.incremental(text[i], 23, cache);
            for (int j = 0; j < 256; ++j)
                assert(std::abs(logits[i][j] - actual[j]) < 2e-6);
        }
    }
}
void derivatives(unsigned mask) {
    Config c;
    c.d = 8;
    c.hi = 5;
    c.lo = 2;
    c.tol = 0;
    c.math = Math::FP32;
    c.arch.mask = mask;
    c.arch.channels = 6;
    c.anchors = 0;
    c.learn_decay = true;
    c.fast = 3;
    c.parallel = false;
    std::mt19937 seed(47);
    Model m(c, seed);
    auto loss = [&](bool train) {
        State st(c.d);
        m.refresh_decay();
        for (auto &p : m.p)
            p.refresh(c);
        return m.block("abccabba", st, train);
    };
    loss(true);
    std::vector<V> grads;
    for (auto &p : m.p)
        grads.push_back(p.g);
    for (size_t k : {0u, 2u, 4u, 5u}) {
        auto &g = grads[k];
        int j = std::max_element(g.begin(), g.end(),
                                 [](float a, float b) { return std::abs(a) < std::abs(b); }) -
                g.begin();
        auto &w = m.p[k].w[j];
        float orig = w;
        w = orig + .001f;
        double a = loss(false);
        w = orig - .001f;
        double b = loss(false);
        w = orig;
        double numerical = (a - b) / .002;
        std::cout << "mask=" << mask << " tensor=" << k << " gradient=" << g[j]
                  << " numerical=" << numerical << std::endl;
        assert(std::abs(g[j] - numerical) < .0005);
    }
}
int main() {
    for (unsigned bit = 1; bit <= 256; bit *= 2)
        streaming(bit, false, true);
    streaming(511, true, true);
    streaming(511, false, false);
    derivatives(research::Phase | research::Quadratic);
    derivatives(research::Adaptive);
    derivatives(research::Anderson);
    derivatives(research::Anderson | research::Adaptive);
}

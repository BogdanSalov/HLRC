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
    c.arch.heads = 2;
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
void derivatives(unsigned mask, bool base = true) {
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
    c.arch.heads = 2;
    if (!base) {
        c.conv = 0;
        c.state_norm = c.selective = false;
    }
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
    std::vector<size_t> tensors{0, 2, 4, 5};
    for (size_t k = 6; k < m.p.size(); ++k)
        tensors.push_back(k);
    for (size_t k : tensors) {
        auto &g = grads[k];
        int j = std::max_element(g.begin(), g.end(),
                                 [](float a, float b) { return std::abs(a) < std::abs(b); }) -
                g.begin();
        auto &w = m.p[k].w[j];
        float orig = w;
        // The normalised L3 input curves strongly along the byte vectors.
        float h = k ? .001f : .0003f;
        w = orig + h;
        double a = loss(false);
        w = orig - h;
        double b = loss(false);
        w = orig;
        double numerical = (a - b) / (2 * h);
        std::cout << "mask=" << mask << " tensor=" << k << " gradient=" << g[j]
                  << " numerical=" << numerical << std::endl;
        assert(std::abs(g[j] - numerical) < .0005 + .0005 * std::abs(numerical));
    }
}
int main() {
    for (unsigned bit = 1; bit <= research::All; bit *= 2)
        streaming(bit, false, true);
    streaming(research::All, true, true);
    streaming(research::All, false, false);
    derivatives(0, false);
    derivatives(0);
    derivatives(research::Associative | research::Shift | research::Phase);
    derivatives(research::Phase | research::Quadratic);
    derivatives(research::Adaptive);
    derivatives(research::Anderson);
    derivatives(research::Anderson | research::Adaptive);
}

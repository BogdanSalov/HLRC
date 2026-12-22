#define main hlrc_program
#include "HLRC.cpp"
#undef main
#include <cassert>

using namespace hlrc;
int main() {
    std::mt19937 rng(42);
    for (float x : {0.f, 1e-8f, -0.3f, 1.f, 400000.f}) {
        auto a = LogSigned::from_float(x);
        assert(a.to_float() == x);
        assert(std::abs(LogSigned::mul(a, a).to_float() - x * x) <= 2e-6f * x * x);
    }
    HlrcNet net(2, 3, 2, rng);
    std::vector<float> x{0.8f, -0.5f}, y{0.4f, 0.7f};
    auto trained = net;
    trained.train_step(x, y, 0.1f);
    for (size_t i = 0; i < net.W1.size(); ++i) {
        auto plus = net, minus = net;
        plus.W1[i] += 0.001f;
        minus.W1[i] -= 0.001f;
        float slope = (plus.train_step(x, y, 0) - minus.train_step(x, y, 0)) / 0.002f;
        assert(std::abs(slope - (net.W1[i] - trained.W1[i]) / 0.1f) < 0.001f);
    }
    std::cout << "OK\n";
}

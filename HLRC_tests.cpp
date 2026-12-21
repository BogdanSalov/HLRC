#define main hlrc_program
#include "HLRC.cpp"
#undef main
#include <cassert>

using namespace hlrc;
void compare(const TextBlockLM &a, const TextBlockLM &b) {
    for (size_t i = 0; i < a.emb.size(); ++i) {
        assert(std::abs(a.emb[i] - b.emb[i]) < 1e-6);
        assert(std::abs(a.proj[i] - b.proj[i]) < 1e-6);
    }
}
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
    uint8_t data[71];
    for (auto &v : data)
        v = rng() % 5;
    TextBlockLM base(67, 8, rng);
    auto a = base, b = base, c = base;
    float loss = a.step_block(data, 0.4f, true);
    float check = train_block_checkpointed(data, 67, 256, 8, 12, 5, 0.85f, 0.4f, b.emb, b.proj);
    assert(std::abs(loss - check) < 1e-5);
    compare(a, b);
    train_epoch_parallel(c, {data}, 0.4f, rng);
    compare(a, c);
    std::vector<const uint8_t *> blocks{data, data + 1, data + 2, data + 3, data + 4};
    auto seed = rng;
    train_epoch_parallel(a, blocks, 0.4f, rng, 3, 1);
    train_epoch_parallel(b, blocks, 0.4f, seed, 3, 3);
    compare(a, b);
    assert(a.generate("", 5, rng).size() == 5);
    assert(a.generate("abc", 0, rng) == "abc");
    auto path = std::filesystem::temp_directory_path() /
                ("hlrc-" + std::to_string(Clock::now().time_since_epoch().count()));
    assert(a.save_weights(path.string()));
    assert(c.load_weights(path.string()));
    compare(a, c);
    std::filesystem::resize_file(path, 30);
    assert(!base.load_weights(path.string()));
    std::filesystem::remove(path);
    std::cout << "OK\n";
}

#pragma once
namespace modern::research {
template <class Tape> int interact(Tape &t, int a, float gain, Counters *stats) {
    int d = t.x(a).size(), shift = std::max(1, d / 4 + 1) % d;
    int out = t.allocate(d);
    Vec values(d);
    auto &input = t.x(a), &output = t.x(out);
    for (int j = 0; j < d; ++j) {
        float u = input[j];
        values[j] = std::tanh(u * input[(j + shift) % d]);
        float delta = gain * values[j];
        output[j] = u + delta;
        if (stats)
            stats->quadratic_sq += delta * delta;
    }
    t.ops.emplace_back([=, &t, values = std::move(values)] {
        auto &u0 = t.x(a), &ga = t.g(a), &go = t.g(out);
        for (int j = 0; j < d; ++j) {
            int k = (j + shift) % d;
            float v = values[j], g = go[j];
            float u = g * gain * (1 - v * v);
            ga[j] += g + u * u0[k];
            ga[k] += u * u0[j];
        }
    });
    return out;
}
} // namespace modern::research

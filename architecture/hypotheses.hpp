#pragma once
namespace modern::research {
// Three competing latent forecasts: persistence, extrapolation, mean reversion.
// The forecast distribution is a spherical Gaussian in the selected subspace.
struct Forecasts {
    std::array<Vec, 3> prediction;
    std::array<float, 3> mass{1.f / 3, 1.f / 3, 1.f / 3};
    Vec last;
    void step(const Vec &input, const Vec &context, Vec &out, int width, Counters *s) {
        int n = std::min<int>(width, input.size());
        if (last.empty()) {
            last.assign(n, 0);
            for (auto &p : prediction)
                p.resize(n);
        }
        float total = 0;
        for (int i = 0; i < 3; ++i) {
            float loss = 0;
            for (int j = 0; j < n; ++j) {
                float r = input[j] - prediction[i][j];
                loss += r * r;
            }
            mass[i] = (.97f * mass[i] + .01f) * std::exp(-std::min(25.f, 20 * loss / n));
            total += mass[i];
        }
        for (auto &w : mass)
            w /= total;
        for (int i = 0; i < 3; ++i) {
            if (s)
                s->entropy -= mass[i] * std::log(mass[i]);
            bool reset = mass[i] < .015f;
            if (reset && s)
                ++s->renewals;
            for (int j = 0; j < n; ++j) {
                float u = input[j], base = context[j];
                float forecast = i == 0 ? u : i == 1 ? u + .45f * (u - last[j]) : 2 * base - u;
                if (reset)
                    forecast = base + .25f * input[(j + i + 1) % n];
                prediction[i][j] = .3f * prediction[i][j] + .7f * forecast;
                out[j] += .3f * mass[i] * (prediction[i][j] - base);
            }
        }
        std::copy_n(input.begin(), n, last.begin());
    }
};
} // namespace modern::research

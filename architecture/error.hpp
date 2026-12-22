#pragma once
namespace modern::research {
// The diagonal predictor uses exponentially weighted least squares. Its sufficient
// statistics are online state; gradients flow through the prediction and error EMA.
struct ErrorMemory {
    std::vector<float> ema, xy, xx;
    template <class Tape> int update(Tape &t, int a, int prev, int old, const Options &o, Counters *s) {
        int d = t.x(a).size();
        if (ema.empty()) {
            ema.resize(d);
            xy.resize(d);
            xx.resize(d);
        }
        int m = t.allocate(d);
        std::vector<float> coeff(d);
        float rho = o.rho;
        auto &input = t.x(a), &state = t.x(prev), &out = t.x(m);
        for (int j = 0; j < d; ++j) {
            float u = input[j], v = state[j];
            coeff[j] = std::clamp((xy[j] + .001f) / (xx[j] + .001f), -2.f, 2.f);
            float err = u - coeff[j] * v;
            if (s)
                s->error_sq += err * err;
            ema[j] = rho * ema[j] + (1 - rho) * err;
            out[j] = ema[j];
            xy[j] = .98f * xy[j] + .02f * u * v;
            xx[j] = .98f * xx[j] + .02f * v * v;
        }
        t.ops.emplace_back([=, &t, coeff = std::move(coeff)] {
            auto &gm = t.g(m), &ga = t.g(a), &gp = t.g(prev);
            float *prior = old >= 0 ? t.g(old).data() : nullptr;
            for (int j = 0; j < d; ++j) {
                float g = gm[j];
                ga[j] += (1 - rho) * g;
                gp[j] -= (1 - rho) * coeff[j] * g;
                if (old >= 0)
                    prior[j] += rho * g;
            }
        });
        return m;
    }
};
} // namespace modern::research

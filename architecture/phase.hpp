#pragma once
#include <vector>
#include <cmath>
namespace modern::research {
// Pairwise rotation followed by channel-specific decay. The transpose is used in reverse.
struct Rotation {
    std::vector<float> cs, sn;
    explicit Rotation(int n) : cs(n / 2), sn(n / 2) {
        for (int i = 0; i < n / 2; ++i) {
            double angle = 1.57079632679 * std::pow(1. / 256, i / double(std::max(1, n / 2 - 1)));
            cs[i] = std::cos(angle);
            sn[i] = std::sin(angle);
        }
    }
    void step(const std::vector<float> &prev, const std::vector<float> &input,
              const std::vector<float> &decay, std::vector<float> &out) const {
        for (size_t i = 0; i < cs.size(); ++i) {
            size_t j = 2 * i;
            float a = prev[j], b = prev[j + 1];
            out[j] = decay[j] * (cs[i] * a - sn[i] * b) + (1 - decay[j]) * input[j];
            out[j + 1] = decay[j + 1] * (sn[i] * a + cs[i] * b) + (1 - decay[j + 1]) * input[j + 1];
        }
    }
    using Vector = std::vector<float>;
    void backward(const Vector &grad, const Vector &input, const Vector &initial, const Vector *previous,
                  const Vector &decay, Vector &dx, Vector *dprev, Vector *dd) const {
        for (size_t k = 0; k < cs.size(); ++k) {
            int j = 2 * k;
            float u = grad[j], v = grad[j + 1], cs = this->cs[k], sn = this->sn[k];
            if (dd) {
                const auto &prev = previous ? *previous : initial;
                (*dd)[j] += u * (cs * prev[j] - sn * prev[j + 1] - input[j]) * decay[j] * (1 - decay[j]);
                (*dd)[j + 1] += v * (sn * prev[j] + cs * prev[j + 1] - input[j + 1]) * decay[j + 1] *
                                (1 - decay[j + 1]);
            }
            dx[j] += (1 - decay[j]) * u;
            dx[j + 1] += (1 - decay[j + 1]) * v;
            if (dprev) {
                (*dprev)[j] += cs * decay[j] * u + sn * decay[j + 1] * v;
                (*dprev)[j + 1] += -sn * decay[j] * u + cs * decay[j + 1] * v;
            }
        }
    }
};
} // namespace modern::research

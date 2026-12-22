#pragma once
namespace modern::research {
// Depth 2/3 Anderson mixing, with a ridge on the non-current coefficients.
// A discrete relaxation policy and a rejection guard keep branch decisions fixed
// during differentiation. The least-squares coefficients are differentiated.
struct Mixing {
    float omega = .35f;
    std::array<float, 3> alpha{1, 0, 0};
    float inv00 = 0, inv01 = 0, inv11 = 0;
    int depth = 1;
    void solve(const float *z, int d, int iteration, const Options &o) {
        auto r = [&](int k, int j) { return z[j + d - 2 * k * d] - z[j - 2 * k * d]; };
        if (!iteration)
            return;
        double a = 1e-6, b = 0, c = 1e-6, u = 0, v = 0, now = 0, prev = 0;
        bool three = iteration >= 2 && o.history == 3;
        for (int j = 0; j < d; ++j) {
            float f = r(0, j), old = r(1, j);
            now += f * f;
            prev += old * old;
            if (o.on(Anderson)) {
                double x = old - f, y = three ? r(2, j) - f : 0;
                a += x * x;
                b += x * y;
                c += y * y;
                u -= x * f;
                v -= y * f;
            }
        }
        if (o.on(Adaptive))
            omega = now > prev ? .25f : now < .8 * prev ? .85f : .55f;
        if (!o.on(Anderson) || now > prev * 1.1)
            return;
        double det = a * c - b * b;
        if (!(det > 0))
            return;
        double x = (c * u - b * v) / det, y = (a * v - b * u) / det;
        if (!std::isfinite(x + y) || std::abs(x) + std::abs(y) > 2.)
            return;
        depth = three ? 3 : 2;
        inv00 = c / det;
        inv01 = -b / det;
        inv11 = three ? a / det : 0;
        alpha = {float(1 - x - y), float(x), float(y)};
    }
    void forward(const float *z, int d, float *out) const {
        for (int j = 0; j < d; ++j)
            out[j] = alpha[0] * ((1 - omega) * z[j] + omega * z[d + j]);
        for (int k = 1; k < depth; ++k) {
            const float *v = z - 2 * k * d;
            for (int j = 0; j < d; ++j)
                out[j] += alpha[k] * ((1 - omega) * v[j] + omega * v[d + j]);
        }
    }
    // Adjoint of the regularized residual minimization, in a 4-slot ring.
    void backward(const float *z, int d, int i, Vec &dz, Vec &dv) const {
        if (depth == 1) {
            float *a = dz.data() + (i % 4) * d, *b = dv.data() + (i % 4) * d;
            const float *g = dz.data() + ((i + 1) % 4) * d;
            for (int j = 0; j < d; ++j) {
                float dr = omega * g[j];
                a[j] += g[j] - dr;
                b[j] += dr;
            }
        } else if (depth == 2)
            adjoint<2>(z, d, i, dz, dv);
        else
            adjoint<3>(z, d, i, dz, dv);
    }
    template <int N> void adjoint(const float *z, int d, int i, Vec &dz, Vec &dv) const {
        auto r = [&](int k, int j) { return z[j + d - 2 * k * d] - z[j - 2 * k * d]; };
        const float *g = dz.data() + ((i + 1) % 4) * d;
        float rhs[3] = {}, p[3] = {};
        for (int k = 1; k < N; ++k)
            for (int j = 0; j < d; ++j)
                rhs[k] += g[j] * (z[j - 2 * k * d] - z[j] + omega * (r(k, j) - r(0, j)));
        p[1] = inv00 * rhs[1] + inv01 * rhs[2];
        p[2] = inv01 * rhs[1] + inv11 * rhs[2];
        p[0] = -p[1] - p[2];
        for (int j = 0; j < d; ++j) {
            float rp = 0, ra = 0;
            for (int k = 0; k < N; ++k) {
                rp += p[k] * r(k, j);
                ra += alpha[k] * r(k, j);
            }
            for (int k = 0; k < N; ++k) {
                int idx = ((i - k) % 4) * d + j;
                float dr = omega * alpha[k] * g[j] - alpha[k] * rp - p[k] * ra;
                dz[idx] += alpha[k] * g[j] - dr;
                dv[idx] += dr;
            }
        }
    }
};
template <class Model>
void solver_backward(Model &m, const std::vector<int> &inputs, const std::vector<int> &outputs, int bias,
                     size_t stride, const std::vector<Mixing> &coeff) {
    int d = m.d;
    Vec dz(4 * d), dv(4 * d), pre(d);
    for (int t = int(inputs.size()) - 1; t >= 0; --t) {
        auto *ga = m.g(inputs[t]).data(), *gb = m.g(bias).data();
        std::fill(dz.begin(), dz.end(), 0);
        std::fill(dv.begin(), dv.end(), 0);
        std::copy_n(m.g(outputs[t]).data(), d, dz.data() + (m.steps[t] % 4) * d);
        for (int i = m.steps[t] - 1; i >= 0; --i) {
            const float *z = m.history.data() + stride * t + 2 * i * d;
            coeff[t * m.c.hi + i].backward(z, d, i, dz, dv);
            int idx = (i % 4) * d;
            for (int j = 0; j < d; ++j) {
                pre[j] = dv[idx + j] * (1 - z[d + j] * z[d + j]);
                gb[j] += pre[j];
                ga[j] += pre[j];
            }
            dense_backward(m.p[2], z, pre.data(), dz.data() + idx, d, d);
            std::fill_n(dz.data() + ((i + 1) % 4) * d, d, 0);
            std::fill_n(dv.data() + ((i + 1) % 4) * d, d, 0);
        }
        for (int j = 0; j < d; ++j)
            ga[j] += dz[j];
    }
}
} // namespace modern::research

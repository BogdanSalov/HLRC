#include <sstream>
#include <cstdio>
#include <utility>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <type_traits>
#include <climits>
#include <stdexcept>
#include <filesystem>
#include <future>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <fstream>
#include <string_view>
#include <thread>
#include <numeric>

namespace hlrc {

using Clock = std::chrono::steady_clock;

// Only the coordinating thread writes progress. Keep stdout usable for generated text.
class Progress {
    static bool terminal() {
#ifdef _WIN32
        return _isatty(_fileno(stderr)) != 0;
#else
        return isatty(fileno(stderr)) != 0;
#endif
    }
    bool live = terminal();
    std::string name;
    size_t total;
    size_t width = 0;
    Clock::time_point start = Clock::now(), last = start;

    void display(std::string line) {
        if (live) {
            if (line.size() < width) line.append(width - line.size(), ' ');
            width = line.size();
            line.insert(0, 1, '\r');
        } else {
            line += '\n';
        }
        std::cerr << line;
    }

public:
    Progress(std::string label, size_t predictions, bool first = true)
        : name(std::move(label)), total(predictions) {
        if (live || first) display(name + "   0%  starting...");
    }
    void report(size_t done, double mean_loss) {
        auto now = Clock::now();
        if (!done || done >= total || now - last < std::chrono::seconds(live ? 1 : 60)) return;
        last = now;
        double rate = done / std::chrono::duration<double>(now - start).count();
        auto eta = static_cast<uint64_t>(std::ceil((total - done) / rate));
        std::ostringstream s;
        s << name << ' ' << std::setw(3) << std::min(99, int(100.0 * done / total))
          << "%  loss " << std::fixed << std::setprecision(4) << mean_loss
          << "  " << std::setprecision(1) << rate / 1024 << " KiB/s  ETA "
          << std::setfill('0') << std::setw(2) << eta / 3600 << ':'
          << std::setw(2) << (eta / 60) % 60 << ':' << std::setw(2) << eta % 60;
        display(s.str());
    }
    void clear() {
        if (width) std::cerr << ("\r" + std::string(width, ' ') + "\r");
        width = 0;
    }
    ~Progress() { clear(); }
};

template <typename Fn>
double bench_ms(int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, iters);
}

inline float cosine_similarity(const float* a, const float* b, int dim) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int d = 0; d < dim; ++d) {
        dot += static_cast<double>(a[d]) * b[d];
        na += static_cast<double>(a[d]) * a[d];
        nb += static_cast<double>(b[d]) * b[d];
    }
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
}

// ============================================================================
// 1. Рівень 1: Факторизована лог-знакова алгебра + лінійний залишок
// ============================================================================
struct LogSigned {
    float log_mag = -1e9f; // ln(|v| + eps)
    float sign = 0.0f;      // -1, 0, +1
    float residual = 0.0f;  // малий лінійний залишок

    static constexpr float kEps = 1e-6f;

    static LogSigned from_float(float v, float res_ratio = 0.05f) {
        if (std::abs(v) < kEps) return {-1e9f, 0.0f, v};
        const float core = v * (1.0f - res_ratio);
        if (std::abs(core) < kEps) return {-1e9f, 0, v};
        const float log_abs = std::clamp(std::log(std::abs(core)), -30.f, 12.f);
        const float sign = std::copysign(1.f, core);
        return {log_abs, sign, v - sign * std::exp(log_abs)};
    }

    float to_float() const {
        return sign == 0 ? residual : sign * std::exp(log_mag) + residual;
    }

    static LogSigned mul(const LogSigned& a, const LogSigned& b) {
        const float sign = a.sign * b.sign;
        const float log_abs = a.log_mag + b.log_mag;
        if (!sign || log_abs < -30 || log_abs > 12)
            return from_float(a.to_float() * b.to_float());
        // (A + rA)(B + rB) = AB + A rB + rA (B + rB)
        return {log_abs, sign, a.sign * std::exp(a.log_mag) * b.residual
                               + a.residual * b.to_float()};
    }

    static LogSigned add_approx(const LogSigned& a, const LogSigned& b) {
        return from_float(a.to_float() + b.to_float(), 0.05f);
    }
};

inline void log_matvec(const std::vector<LogSigned>& W, // [out_dim * in_dim]
                       const std::vector<float>& x,     // [in_dim]
                       int in_dim, int out_dim,
                       std::vector<float>& y) {
    y.assign(out_dim, 0.0f);
    std::vector<LogSigned> lx(in_dim);
    for (int i = 0; i < in_dim; ++i) lx[i] = LogSigned::from_float(x[i], 0.02f);

    for (int o = 0; o < out_dim; ++o) {
        float acc = 0.0f;
        const LogSigned* row = &W[o * in_dim];
        for (int i = 0; i < in_dim; ++i) {
            acc += LogSigned::mul(row[i], lx[i]).to_float();
        }
        y[o] = acc;
    }
}

inline void dense_matvec(const std::vector<float>& W,
                         const std::vector<float>& x,
                         int in_dim, int out_dim,
                         std::vector<float>& y) {
    y.assign(out_dim, 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        float acc = 0.0f;
        const float* row = &W[o * in_dim];
        for (int i = 0; i < in_dim; ++i) acc += row[i] * x[i];
        y[o] = acc;
    }
}

// ============================================================================
// 2. Рівень 2: Спектрально-рекурентне змішування + розріджені «якорі»
// ============================================================================
struct SpectralAnchorMixer {
    int seq_len;
    int dim;
    int top_k_anchors;
    std::vector<float> decay;

    SpectralAnchorMixer(int T, int D, int K = 2)
        : seq_len(T), dim(D), top_k_anchors(std::min(K, T)), decay(D, 0.85f) {
        for (int d = 0; d < D; ++d) {
            decay[d] = 0.65f + 0.30f * (static_cast<float>(d) / std::max(1, D - 1));
        }
    }

    void forward(const std::vector<float>& X, std::vector<float>& Y) const {
        Y.assign(seq_len * dim, 0.0f);
        std::vector<float> state(dim, 0.0f);

        for (int t = 0; t < seq_len; ++t) {
            for (int d = 0; d < dim; ++d) {
                float x_td = X[t * dim + d];
                state[d] = decay[d] * state[d] + (1.0f - decay[d]) * x_td;
                Y[t * dim + d] = state[d];
            }
        }

        const int last_t = seq_len - 1;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim) + 1e-5f);
        for (int k = 0; k < top_k_anchors; ++k) {
            int anchor_t = (k == top_k_anchors - 1) ? last_t : k;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot += X[last_t * dim + d] * X[anchor_t * dim + d];
            }
            float weight = std::tanh(dot * inv_sqrt_d) * 0.25f;
            for (int d = 0; d < dim; ++d) {
                Y[last_t * dim + d] += weight * X[anchor_t * dim + d];
            }
        }
    }
};

inline void full_attention_forward(const std::vector<float>& X,
                                   int T, int D,
                                   std::vector<float>& Y) {
    Y.assign(T * D, 0.0f);
    std::vector<float> scores(T, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D) + 1e-5f);

    for (int i = 0; i < T; ++i) {
        float max_s = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < T; ++j) {
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += X[i * D + d] * X[j * D + d];
            scores[j] = dot * scale;
            if (scores[j] > max_s) max_s = scores[j];
        }
        double sum_e = 0.0;
        for (int j = 0; j < T; ++j) {
            scores[j] = std::exp(scores[j] - max_s);
            sum_e += scores[j];
        }
        const float inv_sum = static_cast<float>(1.0 / (sum_e + 1e-8));
        for (int j = 0; j < T; ++j) {
            float w = scores[j] * inv_sum;
            for (int d = 0; d < D; ++d) Y[i * D + d] += w * X[j * D + d];
        }
    }
}

// ============================================================================
// 3. Рівень 3: Контрактивне неявне оновлення фіксованої точки
// ============================================================================
struct ContractiveBlock {
    int dim;
    float alpha = 0.35f;
    int max_iters = 4;
    std::vector<float> W;
    std::vector<float> b;

    ContractiveBlock(int D, std::mt19937& rng) : dim(D), W(D * D), b(D, 0.0f) {
        std::normal_distribution<float> dist(0.0f, 0.15f / std::sqrt(static_cast<float>(D)));
        for (auto& v : W) v = dist(rng);
    }

    void solve_fixed_point(const std::vector<float>& x, std::vector<float>& z) const {
        z = x;
        std::vector<float> next_z(dim, 0.0f);
        for (int it = 0; it < max_iters; ++it) {
            for (int i = 0; i < dim; ++i) {
                float acc = b[i] + x[i];
                const float* row = &W[i * dim];
                for (int j = 0; j < dim; ++j) acc += row[j] * z[j];
                next_z[i] = (1.0f - alpha) * z[i] + alpha * std::tanh(acc);
            }
            z.swap(next_z);
        }
    }
};

// ============================================================================
// 4. Рівень 4: Багатосіткове блочне декодування + Проста мережа HlrcNet
// ============================================================================
struct HlrcNet {
    int in_dim;
    int hid_dim;
    int out_dim;

    std::vector<float> W1;
    std::vector<float> b1;
    std::vector<float> W2;
    std::vector<float> b2;
    LogSigned residual_scale = LogSigned::from_float(0.25f, 0.05f);

    HlrcNet(int in_d, int hid_d, int out_d, std::mt19937& rng)
        : in_dim(in_d), hid_dim(hid_d), out_dim(out_d),
          W1(hid_d * in_d), b1(hid_d, 0.0f),
          W2(out_d * hid_d), b2(out_d, 0.0f) {
        std::normal_distribution<float> d1(0.0f, std::sqrt(2.0f / in_d));
        std::normal_distribution<float> d2(0.0f, std::sqrt(2.0f / hid_d));
        for (auto& v : W1) v = d1(rng);
        for (auto& v : W2) v = d2(rng);
    }

    void forward(const std::vector<float>& x,
                 std::vector<float>& h_pre,
                 std::vector<float>& h,
                 std::vector<float>& y) const {
        if (x.size() != size_t(in_dim)) throw std::invalid_argument("input size");
        h_pre.resize(hid_dim);
        h.resize(hid_dim);
        y.resize(out_dim);

        for (int i = 0; i < hid_dim; ++i) {
            float acc = b1[i];
            const float* row = &W1[i * in_dim];
            for (int j = 0; j < in_dim; ++j) acc += row[j] * x[j];
            h_pre[i] = acc;
            h[i] = std::tanh(acc);
        }

        for (int i = 0; i < hid_dim; ++i) {
            h[i] = 0.7f * h[i] + 0.3f * std::tanh(h[i] + 0.1f * h_pre[i]);
        }

        float res_gain = residual_scale.to_float();
        for (int o = 0; o < out_dim; ++o) {
            float acc = b2[o];
            const float* row = &W2[o * hid_dim];
            for (int i = 0; i < hid_dim; ++i) acc += row[i] * h[i];
            y[o] = acc + res_gain * (o < in_dim ? x[o] : 0.0f);
        }
    }

    float train_step(const std::vector<float>& x, const std::vector<float>& target, float lr) {
        std::vector<float> h_pre, h, y;
        if (target.size() != size_t(out_dim)) throw std::invalid_argument("target size");
        forward(x, h_pre, h, y);

        float loss = 0.0f;
        std::vector<float> dy(out_dim, 0.0f);
        for (int o = 0; o < out_dim; ++o) {
            float diff = y[o] - target[o];
            loss += diff * diff;
            dy[o] = 2.0f * diff / out_dim;
        }
        loss /= out_dim;

        std::vector<float> dh(hid_dim, 0.0f);
        for (int o = 0; o < out_dim; ++o) {
            b2[o] -= lr * dy[o];
            const float* row = &W2[o * hid_dim];
            for (int i = 0; i < hid_dim; ++i) {
                dh[i] += row[i] * dy[o];
                W2[o * hid_dim + i] -= lr * dy[o] * h[i];
            }
        }

        for (int i = 0; i < hid_dim; ++i) {
            const float u = std::tanh(h_pre[i]);
            const float v = std::tanh(u + 0.1f * h_pre[i]);
            const float du = 1.f - u * u;
            const float dtanh = 0.7f * du + 0.3f * (1.f - v * v) * (du + 0.1f);
            float grad_h = dh[i] * dtanh;
            b1[i] -= lr * grad_h;
            for (int j = 0; j < in_dim; ++j) {
                W1[i * in_dim + j] -= lr * grad_h * x[j];
            }
        }
        return loss;
    }

    std::vector<float> multigrid_decode(const std::vector<float>& x0, int steps) const {
        if (steps < 0 || (steps > 1 && in_dim != out_dim) || steps > INT_MAX / out_dim)
            throw std::invalid_argument("multigrid dimensions");
        std::vector<float> seq(steps * out_dim, 0.0f);
        std::vector<float> h_pre, h, y, cur = x0;

        for (int s = 0; s < steps; s += 2) {
            forward(cur, h_pre, h, y);
            for (int o = 0; o < out_dim; ++o) seq[s * out_dim + o] = y[o];
            if (s + 1 < steps) {
                for (int o = 0; o < out_dim; ++o) seq[(s + 1) * out_dim + o] = y[o];
            }
            cur = y;
        }
        for (int s = 1; s < steps; s += 2) {
            std::vector<float> prev_y(seq.begin() + (s - 1) * out_dim, seq.begin() + s * out_dim);
            forward(prev_y, h_pre, h, y);
            for (int o = 0; o < out_dim; ++o) {
                seq[s * out_dim + o] = 0.5f * seq[s * out_dim + o] + 0.5f * y[o];
            }
        }
        return seq;
    }
};

// ============================================================================
// 5. Блочне навчання тексту + Gradient Checkpointing + Chunked Cross-Entropy
// ============================================================================
struct CheckpointTape {
    int seg_len;
    std::vector<float> states; // [(num_segs + 1) * dim]
};

inline void forward_segment(const uint8_t* block,
                            int t0, int t1, int dim, float decay,
                            const std::vector<float>& emb,
                            const std::vector<float>& state_in,
                            std::vector<float>& h_out,
                            std::vector<float>& state_out) {
    const int len = t1 - t0;
    h_out.resize(len * dim);
    state_out = state_in;

    for (int i = 0; i < len; ++i) {
        const int t = t0 + i;
        const float* e = &emb[block[t] * dim];
        float* ht = &h_out[i * dim];
        for (int d = 0; d < dim; ++d) {
            state_out[d] = decay * state_out[d] + (1.0f - decay) * e[d];
            ht[d] = std::tanh(state_out[d] + 0.5f * e[d]);
        }
    }
}

inline float chunked_ce_segment(const uint8_t* block,
                                int t0, int t1, int T, int V, int dim,
                                int ce_chunk,
                                const std::vector<float>& h_seg,
                                const std::vector<float>& proj,
                                std::vector<float>& grad_h_seg,
                                std::vector<float>& grad_proj) {
    grad_h_seg.assign((t1 - t0) * dim, 0.0f);
    std::vector<float> logits(ce_chunk * V);
    std::vector<float> probs(V);

    float loss_sum = 0.0f;

    for (int cs = t0; cs < t1; cs += ce_chunk) {
        const int ce = std::min(cs + ce_chunk, t1);
        const int c_len = ce - cs;

        for (int k = 0; k < c_len; ++k) {
            const int t = cs + k;
            if (t + 1 >= T) continue;

            const float* ht = &h_seg[(t - t0) * dim];
            float* lrow = &logits[k * V];

            float max_l = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) {
                const float* pv = &proj[v * dim];
                float acc = 0.0f;
                for (int d = 0; d < dim; ++d) acc += pv[d] * ht[d];
                lrow[v] = acc;
                if (acc > max_l) max_l = acc;
            }

            double sum_e = 0.0;
            for (int v = 0; v < V; ++v) {
                probs[v] = std::exp(lrow[v] - max_l);
                sum_e += probs[v];
            }
            const float inv_sum = static_cast<float>(1.0 / sum_e);
            for (int v = 0; v < V; ++v) probs[v] *= inv_sum;

            const uint8_t target = block[t + 1];
            loss_sum += (max_l - lrow[target]) + std::log(sum_e);

            float* gh = &grad_h_seg[(t - t0) * dim];
            for (int v = 0; v < V; ++v) {
                const float dlog = probs[v] - (v == target ? 1.0f : 0.0f);
                float* gpv = &grad_proj[v * dim];
                const float* pv = &proj[v * dim];
                for (int d = 0; d < dim; ++d) {
                    gpv[d] += dlog * ht[d];
                    gh[d] += dlog * pv[d];
                }
            }
        }
    }
    return loss_sum;
}

inline float checkpoint_gradients(const uint8_t* block,
                                      int T, int V, int dim,
                                      int seg_len, int ce_chunk,
                                      float decay, const std::vector<float>& emb,
                                      const std::vector<float>& proj,
                                      std::vector<float>& grad_emb,
                                      std::vector<float>& grad_proj) {
    if (!block || T < 2 || V < 1 || dim < 1 || seg_len < 1 || ce_chunk < 1 ||
        V > INT_MAX / dim || T > (INT_MAX / dim - 1) || T > INT_MAX / 2 ||
        emb.size() != size_t(V * dim) || proj.size() != emb.size() ||
        grad_emb.size() != emb.size() || grad_proj.size() != emb.size())
        throw std::invalid_argument("checkpoint dimensions");
    if (V < 256 && *std::max_element(block, block + T) >= V)
        throw std::invalid_argument("token outside vocabulary");
    seg_len = std::min(seg_len, T);
    ce_chunk = std::min({ce_chunk, seg_len, INT_MAX / V});
    const int num_segs = (T + seg_len - 1) / seg_len;

    CheckpointTape tape{seg_len, std::vector<float>((num_segs + 1) * dim, 0.0f)};
    std::vector<float> cur_state(dim, 0.0f);
    std::vector<float> h_tmp, next_state;

    for (int s = 0; s < num_segs; ++s) {
        const int t0 = s * seg_len;
        const int t1 = std::min(t0 + seg_len, T);
        std::copy(cur_state.begin(), cur_state.end(), &tape.states[s * dim]);
        forward_segment(block, t0, t1, dim, decay, emb, cur_state, h_tmp, next_state);
        cur_state.swap(next_state);
    }
    std::copy(cur_state.begin(), cur_state.end(), &tape.states[num_segs * dim]);

    std::vector<float> grad_state(dim, 0.0f);
    float total_loss = 0.0f;

    for (int s = num_segs - 1; s >= 0; --s) {
        const int t0 = s * seg_len;
        const int t1 = std::min(t0 + seg_len, T);

        std::vector<float> state_in(&tape.states[s * dim], &tape.states[(s + 1) * dim]);
        std::vector<float> h_seg, state_out;
        forward_segment(block, t0, t1, dim, decay, emb, state_in, h_seg, state_out);

        std::vector<float> grad_h_seg;
        total_loss += chunked_ce_segment(block, t0, t1, T, V, dim, ce_chunk,
                                         h_seg, proj, grad_h_seg, grad_proj);

        for (int i = (t1 - t0) - 1; i >= 0; --i) {
            const int t = t0 + i;
            const uint8_t tok = block[t];
            float* ge = &grad_emb[tok * dim];
            const float* ht = &h_seg[i * dim];
            const float* gh = &grad_h_seg[i * dim];

            for (int d = 0; d < dim; ++d) {
                const float d_pre = gh[d] * (1.0f - ht[d] * ht[d]);
                const float d_state = d_pre + grad_state[d];
                ge[d] += d_pre * 0.5f + d_state * (1.0f - decay);
                grad_state[d] = d_state * decay;
            }
        }
    }

    return total_loss / (T - 1);
}

inline float train_block_checkpointed(const uint8_t* block, int T, int V, int dim,
                                      int seg_len, int ce_chunk, float decay, float lr,
                                      std::vector<float>& emb, std::vector<float>& proj) {
    std::vector<float> grad_emb(emb.size()), grad_proj(proj.size());
    const float loss = checkpoint_gradients(block, T, V, dim, seg_len, ce_chunk, decay,
                                            emb, proj, grad_emb, grad_proj);
    const float inv_denom = lr / std::max(1, T - 1);
    for (size_t i = 0; i < proj.size(); ++i) {
        proj[i] -= std::clamp(grad_proj[i] * inv_denom, -5.0f, 5.0f);
    }
    for (size_t i = 0; i < emb.size(); ++i) {
        emb[i] -= std::clamp(grad_emb[i] * inv_denom, -5.0f, 5.0f);
    }
    return loss;
}

struct TextBlockLM {
    static constexpr int V = 256;
    int seq_len;
    int dim;
    float decay_rate = 0.85f;

    std::vector<float> emb;
    std::vector<float> proj;

    TextBlockLM(int T, int D, std::mt19937& rng)
        : seq_len(T), dim(D), emb(V * D), proj(V * D) {
        std::normal_distribution<float> dist(0.0f, 0.08f);
        for (auto& v : emb) v = dist(rng);
        for (auto& v : proj) v = dist(rng);
    }

    float step_block(const uint8_t* block, float lr, bool train) {
        const int T = seq_len;
        const int D = dim;

        std::vector<float> h(T * D, 0.0f);
        std::vector<float> state(D, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float* e = &emb[block[t] * D];
            for (int d = 0; d < D; ++d) {
                state[d] = decay_rate * state[d] + (1.0f - decay_rate) * e[d];
                h[t * D + d] = std::tanh(state[d] + 0.5f * e[d]);
            }
        }

        float total_loss = 0.0f;
        std::vector<float> grad_h(T * D, 0.0f);
        std::vector<float> grad_proj(V * D, 0.0f);
        std::vector<float> grad_emb(V * D, 0.0f);
        std::vector<float> logits(V), probs(V);

        for (int t = 0; t < T - 1; ++t) {
            const float* ht = &h[t * D];
            float max_l = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) {
                const float* pv = &proj[v * D];
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += pv[d] * ht[d];
                logits[v] = acc;
                if (acc > max_l) max_l = acc;
            }

            double sum_e = 0.0;
            for (int v = 0; v < V; ++v) {
                probs[v] = std::exp(logits[v] - max_l);
                sum_e += probs[v];
            }
            const float inv_sum = static_cast<float>(1.0 / sum_e);
            for (int v = 0; v < V; ++v) probs[v] *= inv_sum;

            uint8_t target = block[t + 1];
            total_loss += (max_l - logits[target]) + std::log(sum_e);

            if (train) {
                float* gh = &grad_h[t * D];
                for (int v = 0; v < V; ++v) {
                    float dlog = probs[v] - (v == target ? 1.0f : 0.0f);
                    float* gpv = &grad_proj[v * D];
                    const float* pv = &proj[v * D];
                    for (int d = 0; d < D; ++d) {
                        gpv[d] += dlog * ht[d];
                        gh[d] += dlog * pv[d];
                    }
                }
            }
        }

        const float avg_loss = total_loss / std::max(1, T - 1);
        if (!train) return avg_loss;

        std::vector<float> grad_state(D, 0.0f);
        for (int t = T - 1; t >= 0; --t) {
            uint8_t tok = block[t];
            float* ge = &grad_emb[tok * D];
            for (int d = 0; d < D; ++d) {
                float ht = h[t * D + d];
                float d_pre = grad_h[t * D + d] * (1.0f - ht * ht);
                float d_state = d_pre + grad_state[d];
                ge[d] += d_pre * 0.5f + d_state * (1.0f - decay_rate);
                grad_state[d] = d_state * decay_rate;
            }
        }

        const float scale = lr / std::max(1, T - 1);
        for (size_t i = 0; i < proj.size(); ++i) {
            proj[i] -= std::clamp(grad_proj[i] * scale, -5.0f, 5.0f);
        }
        for (size_t i = 0; i < emb.size(); ++i) {
            emb[i] -= std::clamp(grad_emb[i] * scale, -5.0f, 5.0f);
        }
        return avg_loss;
    }

    std::string generate(const std::string& prompt, int gen_len, std::mt19937& rng) const {
        std::vector<float> state(dim, 0.0f);
        std::string out = prompt;

        auto feed = [&](uint8_t tok) {
            const float* e = &emb[tok * dim];
            std::vector<float> h(dim);
            for (int d = 0; d < dim; ++d) {
                state[d] = decay_rate * state[d] + (1.0f - decay_rate) * e[d];
                h[d] = std::tanh(state[d] + 0.5f * e[d]);
            }
            return h;
        };

        std::vector<float> h(dim, 0.f);
        for (unsigned char c : prompt) h = feed(c);

        std::vector<float> logits(V), probs(V);
        for (int i = 0; i < gen_len; ++i) {
            float max_l = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < V; ++v) {
                const float* pv = &proj[v * dim];
                float acc = 0.0f;
                for (int d = 0; d < dim; ++d) acc += pv[d] * h[d];
                logits[v] = acc;
                if (acc > max_l) max_l = acc;
            }
            for (int v = 0; v < V; ++v) {
                probs[v] = std::exp(logits[v] - max_l);
            }
            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            const auto token = static_cast<uint8_t>(dist(rng));
            out.push_back(static_cast<char>(token));
            if (i + 1 < gen_len) h = feed(token);
        }
        return out;
    }

    bool save_weights(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) return false;

        const char magic[8] = {'H', 'L', 'R', 'C', 'W', 'T', '0', '1'};
        const int32_t v_i = V;
        const int32_t t_i = seq_len;
        const int32_t d_i = dim;

        out.write(magic, sizeof(magic));
        out.write(reinterpret_cast<const char*>(&v_i), sizeof(v_i));
        out.write(reinterpret_cast<const char*>(&t_i), sizeof(t_i));
        out.write(reinterpret_cast<const char*>(&d_i), sizeof(d_i));
        out.write(reinterpret_cast<const char*>(&decay_rate), sizeof(decay_rate));
        out.write(reinterpret_cast<const char*>(emb.data()), static_cast<std::streamsize>(emb.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(proj.data()), static_cast<std::streamsize>(proj.size() * sizeof(float)));
        out.close();
        return static_cast<bool>(out);
    }

    bool load_weights(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;

        char magic[8]{};
        int32_t v_i = 0, t_i = 0, d_i = 0;
        float decay = 0.0f;

        in.read(magic, sizeof(magic));
        in.read(reinterpret_cast<char*>(&v_i), sizeof(v_i));
        in.read(reinterpret_cast<char*>(&t_i), sizeof(t_i));
        in.read(reinterpret_cast<char*>(&d_i), sizeof(d_i));
        in.read(reinterpret_cast<char*>(&decay), sizeof(decay));

        if (std::string_view(magic, 8) != "HLRCWT01" || v_i != V || d_i <= 0 || t_i <= 1) {
            return false;
        }

        if (!in || t_i != seq_len || d_i != dim || !(decay >= 0 && decay <= 1)) return false;
        std::vector<float> e(emb.size()), p(proj.size());
        auto read_array = [&](std::vector<float>& a) {
            return in.read(reinterpret_cast<char*>(a.data()), a.size() * sizeof(float)) &&
                   std::all_of(a.begin(), a.end(), [](float v){ return std::isfinite(v); });
        };
        if (!read_array(e) || !read_array(p) || in.peek() != EOF) return false;
        emb.swap(e);
        proj.swap(p);
        decay_rate = decay;
        return true;
    }
};

inline void run_needle_in_haystack_test(std::mt19937& rng) {
    constexpr int T = 256;
    constexpr int D = 128;
    std::normal_distribution<float> noise(0.0f, 0.35f);
    std::normal_distribution<float> needle_dist(0.0f, 1.5f);

    std::vector<float> needle(D);
    for (int d = 0; d < D; ++d) needle[d] = needle_dist(rng);

    std::cout << "\n[Needle-in-a-Haystack Test | T=" << T << ", D=" << D << "]\n";
    std::cout << "needle_pos | FullAttn cos | SpectralAnchor(K=4) cos\n";
    std::cout << "-----------+--------------+------------------------\n";

    SpectralAnchorMixer mixer(T, D, 4);

    for (int needle_pos : {2, 16, 64, 128, 220}) {
        std::vector<float> X(T * D);
        for (auto& v : X) v = noise(rng);
        for (int d = 0; d < D; ++d) X[needle_pos * D + d] = needle[d];
        // Query contains only the key. Score the unseen payload.
        for (int d = 0; d < D; ++d)
            X[(T - 1) * D + d] = d < D / 2 ? needle[d] : 0.f;

        std::vector<float> Y_full, Y_spec;
        full_attention_forward(X, T, D, Y_full);
        mixer.forward(X, Y_spec);

        float cos_full = cosine_similarity(&Y_full[(T - 1) * D + D / 2], needle.data() + D / 2, D / 2);
        float cos_spec = cosine_similarity(&Y_spec[(T - 1) * D + D / 2], needle.data() + D / 2, D / 2);

        std::cout << std::setw(10) << needle_pos << " | "
                  << std::setw(12) << std::fixed << std::setprecision(4) << cos_full << " | "
                  << std::setw(23) << cos_spec << "\n";
    }
}

inline void run_text_block_training_bench(std::mt19937& rng) {
    std::string corpus;
    const std::string sample =
        "spectral anchor mixer compresses context; "
        "log-signed algebra keeps scale; "
        "block training updates weights; ";
    for (int i = 0; i < 64; ++i) corpus += sample;

    constexpr int T = 64;
    constexpr int D = 64;
    std::vector<const uint8_t*> blocks;
    for (size_t pos = 0; pos + T <= corpus.size(); pos += T) {
        blocks.push_back(reinterpret_cast<const uint8_t*>(corpus.data() + pos));
    }

    TextBlockLM lm(T, D, rng);

    float init_loss = 0.0f;
    for (auto* blk : blocks) init_loss += lm.step_block(blk, 0.0f, false);
    init_loss /= static_cast<float>(blocks.size());

    double epoch_ms = bench_ms(0, 1, [&]() {
        for (auto* blk : blocks) lm.step_block(blk, 0.05f, true);
    });

    float final_loss = init_loss;
    for (int ep = 1; ep < 25; ++ep) {
        float ep_loss = 0.0f;
        for (auto* blk : blocks) ep_loss += lm.step_block(blk, 0.05f, true);
        final_loss = ep_loss / static_cast<float>(blocks.size());
    }

    std::cout << "\n[TextBlockLM | blocks=" << blocks.size() << ", T=" << T << ", D=" << D << "]\n";
    std::cout << "Epoch train time: " << std::fixed << std::setprecision(2) << epoch_ms << " ms\n";
    std::cout << "Loss before: " << std::setprecision(4) << init_loss
              << " | Loss after 25 epochs: " << final_loss
              << " | PPL: " << std::exp(final_loss) << "\n";
    std::cout << "Sample: " << lm.generate("spectral ", 40, rng) << "\n";

    // Перевірка checkpointed + chunked CE на довшому блоці
    constexpr int LONG_T = 256;
    constexpr int V = 256;
    if (corpus.size() >= LONG_T) {
        const auto* long_blk = reinterpret_cast<const uint8_t*>(corpus.data());
        std::vector<float> emb = lm.emb;
        std::vector<float> proj = lm.proj;
        float ckpt_loss = 0.0f;
        double ckpt_ms = bench_ms(1, 5, [&]() {
            ckpt_loss = train_block_checkpointed(long_blk, LONG_T, V, D,
                                                 32, 16, lm.decay_rate, 0.02f, emb, proj);
        });
        std::cout << "[Checkpointed+Chunked CE | T=" << LONG_T << ", seg=32, chunk=16] "
                  << ckpt_ms << " ms | loss=" << ckpt_loss << "\n";
    }
}
struct TrainCliConfig {
    std::string corpus_path;
    std::string weights_path = "hlrc_weights.bin";
    std::string prompt = "spectral ";
    bool load_weights = false;
    bool run_benchmarks = true;
    int seq_len = 64;
    int stride = 64;
    int dim = 64;
    int batch_size = 64;
    int epochs = 25;
    int gen_len = 80;
    float lr = 0.05f;
};

inline TrainCliConfig parse_cli(int argc, char** argv, bool allow_inference = false) {
    TrainCliConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto next_val = [&](std::string& dst) {
            if (++i >= argc) throw std::invalid_argument("missing argument");
            dst = argv[i];
        };
        auto number = [&](auto& value) {
            std::string str;
            next_val(str);
            size_t used = 0;
            if constexpr (std::is_same_v<decltype(value), int&>) value = std::stoi(str, &used);
            else value = std::stof(str, &used);
            if (used != str.size()) throw std::invalid_argument(str);
        };
        if (arg == "--corpus") next_val(cfg.corpus_path);
        else if (arg == "--weights") next_val(cfg.weights_path);
        else if (arg == "--prompt") next_val(cfg.prompt);
        else if (arg == "--load-weights") cfg.load_weights = true;
        else if (arg == "--no-bench") cfg.run_benchmarks = false;
        else if (arg == "--seq-len") number(cfg.seq_len);
        else if (arg == "--stride") number(cfg.stride);
        else if (arg == "--dim") number(cfg.dim);
        else if (arg == "--epochs") number(cfg.epochs);
        else if (arg == "--gen-len") number(cfg.gen_len);
        else if (arg == "--lr") number(cfg.lr);
        else if (arg == "--batch-size") number(cfg.batch_size);
        else throw std::invalid_argument(std::string(arg));
    }
    if (cfg.seq_len < 2 || cfg.dim < 1 || cfg.dim > INT_MAX / 256 ||
        cfg.seq_len > INT_MAX / cfg.dim - 1 || cfg.seq_len > INT_MAX / 2 ||
        cfg.batch_size < 1 || cfg.gen_len < 0 || cfg.epochs < 0 ||
        !std::isfinite(cfg.lr) || cfg.lr < 0 || cfg.weights_path.empty() ||
        (!allow_inference && cfg.corpus_path.empty() && (cfg.load_weights || !cfg.run_benchmarks)))
        throw std::invalid_argument("invalid training arguments or missing --corpus");
    if (cfg.stride <= 0) cfg.stride = cfg.seq_len;
    return cfg;
}

inline std::string read_file_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const auto size = in.tellg();
    if (size <= 0) return {};
    std::string buf(static_cast<size_t>(size), '\0');
    in.seekg(0);
    if (!in.read(buf.data(), size)) return {};
    return buf;
}

inline double train_epoch_parallel(TextBlockLM& lm,
                                   const std::vector<const uint8_t*>& blocks,
                                   float lr,
                                   std::mt19937& rng,
                                   int batch_size = 64,
                                   int num_threads = 0, Progress* progress = nullptr);

inline void train_from_corpus_file(const TrainCliConfig& cfg, std::mt19937& rng) {
    namespace fs = std::filesystem;
    if (fs::exists(cfg.weights_path) && fs::equivalent(cfg.corpus_path, cfg.weights_path))
        throw std::invalid_argument("weights path points to corpus");
    std::string corpus = read_file_bytes(cfg.corpus_path);
    if (corpus.empty()) {
        throw std::runtime_error("cannot read corpus");
    }

    const int T = cfg.seq_len;
    const int D = cfg.dim;
    const int stride = std::min(cfg.stride, T);

    std::vector<const uint8_t*> blocks;
    if (corpus.size() >= size_t(T)) {
        for (size_t pos = 0; pos + static_cast<size_t>(T) <= corpus.size(); pos += static_cast<size_t>(stride)) {
            blocks.push_back(reinterpret_cast<const uint8_t*>(corpus.data() + pos));
        }
    }
    if (blocks.empty()) {
        throw std::runtime_error("short corpus");
    }

    hlrc::TextBlockLM lm(T, D, rng);
    if (cfg.load_weights && !lm.load_weights(cfg.weights_path)) {
        throw std::runtime_error("invalid weights or mismatched --dim / --seq-len");
    }

    float init_loss = 0.0f;
    {
        Progress progress("legacy initial", blocks.size() * (T - 1));
        size_t done = 0;
        for (auto* blk : blocks) {
            init_loss += lm.step_block(blk, 0.0f, false);
            ++done;
            progress.report(done * (T - 1), init_loss / done);
        }
    }
    init_loss /= static_cast<float>(blocks.size());

    std::cout << "Initial loss=" << init_loss << "\n";
    float last_loss = init_loss;
    for (int ep = 0; ep < cfg.epochs; ++ep) {
        const auto t0 = Clock::now();
        Progress progress("legacy " + std::to_string(ep + 1) + "/" + std::to_string(cfg.epochs),
                          blocks.size() * (T - 1), ep == 0);
        last_loss = static_cast<float>(train_epoch_parallel(lm, blocks, cfg.lr, rng, cfg.batch_size, 0, &progress));
        progress.clear();
        const auto t1 = Clock::now();

        if (ep == 0 || (ep + 1) % 5 == 0 || ep + 1 == cfg.epochs) {
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "[Epoch " << (ep + 1) << "/" << cfg.epochs << "] "
                      << "loss=" << std::fixed << std::setprecision(4) << last_loss
                      << " | time=" << std::setprecision(1) << ms << " ms\n";
        }
    }

    if (lm.save_weights(cfg.weights_path)) {
        std::cout << "Ваги збережено у '" << cfg.weights_path << "'\n";
    } else {
        throw std::runtime_error("cannot save weights");
    }

    std::cout << "Генерація: " << lm.generate(cfg.prompt, cfg.gen_len, rng) << "\n";
}

inline double train_epoch_parallel(TextBlockLM& lm,
                                   const std::vector<const uint8_t*>& blocks,
                                   float lr,
                                   std::mt19937& rng,
                                   int batch_size,
                                   int num_threads, Progress* progress) {
    if (blocks.empty()) return 0.0;
    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (num_threads <= 0) num_threads = 4;
    }
    if (batch_size < 1) throw std::invalid_argument("batch_size");
    auto order = blocks;
    std::shuffle(order.begin(), order.end(), rng);
    struct Grad {
        std::vector<float> emb, proj;
        double loss = 0;
        explicit Grad(size_t n) : emb(n), proj(n) {}
    };
    const size_t n = lm.emb.size();
    double loss = 0;
    for (size_t start = 0; start < order.size(); start += batch_size) {
        const size_t count = std::min(size_t(batch_size), order.size() - start);
        const size_t workers = std::min(size_t(num_threads), count);
        std::vector<std::future<Grad>> jobs;
        for (size_t i = 0; i < workers; ++i) {
            jobs.push_back(std::async(workers == 1 ? std::launch::deferred : std::launch::async,
                                      [&, i, start, count, workers] {
                Grad g(n);
                for (size_t j = i; j < count; j += workers)
                    g.loss += checkpoint_gradients(order[start + j], lm.seq_len, lm.V, lm.dim,
                                                   32, 16, lm.decay_rate, lm.emb, lm.proj,
                                                   g.emb, g.proj);
                return g;
            }));
        }
        Grad sum(n);
        for (auto& job : jobs) {
            auto g = job.get();
            loss += g.loss;
            for (size_t k = 0; k < n; ++k) {
                sum.emb[k] += g.emb[k];
                sum.proj[k] += g.proj[k];
            }
        }
        if (!std::isfinite(loss)) throw std::runtime_error("nonfinite loss");
        const float scale = lr / (float(count) * (lm.seq_len - 1));
        for (size_t k = 0; k < n; ++k) {
            lm.emb[k] -= std::clamp(sum.emb[k] * scale, -5.f, 5.f);
            lm.proj[k] -= std::clamp(sum.proj[k] * scale, -5.f, 5.f);
        }
        if (progress) progress->report((start + count) * (lm.seq_len - 1), loss / (start + count));
    }
    return loss / order.size();
}
} // namespace hlrc



void benchmarks() {
    std::mt19937 rng(42);
    volatile float sink = 0.0f;

    // 1. Бенчмарк рівня 1
    {
        constexpr int IN = 512, OUT = 512;
        std::vector<float> W_dense(OUT * IN), x(IN), y_dense, y_log;
        std::vector<hlrc::LogSigned> W_log(OUT * IN);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (auto& v : W_dense) v = dist(rng);
        for (auto& v : x) v = dist(rng);
        for (size_t i = 0; i < W_dense.size(); ++i) {
            W_log[i] = hlrc::LogSigned::from_float(W_dense[i], 0.05f);
        }

        double t_dense = hlrc::bench_ms(5, 30, [&]() {
            hlrc::dense_matvec(W_dense, x, IN, OUT, y_dense);
            sink = sink + y_dense[0];
        });
        double t_log = hlrc::bench_ms(5, 30, [&]() {
            hlrc::log_matvec(W_log, x, IN, OUT, y_log);
            sink = sink + y_log[0];
        });

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "[L1 MatVec 512x512] Dense: " << t_dense << " ms | LogSigned: " << t_log << " ms\n";
    }

    // 2. Бенчмарк рівня 2
    {
        constexpr int T = 256, D = 128;
        std::vector<float> X(T * D), Y_full, Y_spec;
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (auto& v : X) v = dist(rng);

        hlrc::SpectralAnchorMixer mixer(T, D, 4);
        double t_full = hlrc::bench_ms(2, 10, [&]() {
            hlrc::full_attention_forward(X, T, D, Y_full);
            sink = sink + Y_full[0];
        });
        double t_spec = hlrc::bench_ms(5, 30, [&]() {
            mixer.forward(X, Y_spec);
            sink = sink + Y_spec[0];
        });
        std::cout << "[L2 Mixing T=256,D=128] FullAttn: " << t_full << " ms | SpectralAnchor: " << t_spec << " ms\n";
    }

    // 3. Бенчмарк рівня 3
    {
        constexpr int D = 256;
        hlrc::ContractiveBlock block(D, rng);
        std::vector<float> x(D, 0.3f), z;
        double t_fp = hlrc::bench_ms(5, 50, [&]() {
            block.solve_fixed_point(x, z);
            sink = sink + z[0];
        });
        std::cout << "[L3 FixedPoint D=256, iters=4] " << t_fp << " ms\n";
    }

    // 4. Проста мережа HlrcNet + multigrid decode
    {
        constexpr int IN = 8, HID = 32, OUT = 8;
        hlrc::HlrcNet net(IN, HID, OUT, rng);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

        std::vector<float> x(IN), target(OUT);
        float last_loss = 0.0f;
        for (int step = 0; step < 2000; ++step) {
            for (int i = 0; i < IN; ++i) x[i] = dist(rng);
            for (int o = 0; o < OUT; ++o) target[o] = std::sin(x[o]) + 0.5f * x[(o + 1) % IN];
            last_loss = net.train_step(x, target, 0.02f);
        }

        auto decoded = net.multigrid_decode(x, 8);
        std::cout << "[HlrcNet Train 2000 steps] Final MSE: " << last_loss
                  << " | Multigrid block[0]: " << decoded[0] << "\n";
        sink = sink + decoded.back();
    }

    // 5. Тест «голка в стозі сіна»
    hlrc::run_needle_in_haystack_test(rng);

}

#include "modern.hpp"
#include "run_config.hpp"

int main(int argc, char* argv[]) try {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (command == "help" || command == "--help" || command == "-h") {
        std::cout << "hlrc COMMAND [--config config.cfg] [--option value ...]\n"
                     "  train     Train from scratch (replaces weights)\n"
                     "  resume    Continue training existing weights\n"
                     "  generate  Generate text without training\n"
                     "  evaluate  Score saved weights on validation data [--ablate]\n"
                     "  info      Inspect saved weights\n"
                     "  compare   Compare models on a corpus\n"
                     "  experiment  Matched trials [--suite single|combined|leave-one-out|all] [--seeds 42,43]\n"
                     "  See [architecture] in config.cfg. Override with --phase-memory true|false, etc.\n"
                     "  --solver fixed|adaptive|anderson|hybrid [--solver-history 2|3]\n"
                     "  quantize  Export a compact copy [--weight-type int4] [--output FILE]\n"
                     "  --weight-type fp32|int16|int8|int6|int4|int3|int2  Weight format\n"
                     "  --math fp32|log|log16|fp16|bf16  HLRC arithmetic (defaults to saved mode on load)\n"
                     "  hlrc --config FILE.ini  Run a single-mode config\n";
        return 0;
    }
    if (command == "--config" || (!command.empty() && command.front() != '-')) {
        auto options = run_config::expand(argc, argv);
        std::vector<char*> args;
        for (auto& option : options) args.push_back(option.data());
        return modern::run(args.size(), args.data());
    }
    if (argc > 1 && std::string_view(argv[1]) == "--legacy") { ++argv; --argc; }
    else if (argc > 1) return modern::run(argc, argv);
    auto cfg = hlrc::parse_cli(argc, argv);
    if (cfg.run_benchmarks) benchmarks();
    std::mt19937 rng(42);
    if (!cfg.corpus_path.empty()) hlrc::train_from_corpus_file(cfg, rng);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "HLRC: " << e.what() << '\n';
    return 1;
}

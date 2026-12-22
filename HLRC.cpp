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

struct TrainCliConfig {
    std::string corpus_path;
    std::string weights_path = "hlrc_v2.bin";
    std::string prompt = "spectral ";
    bool load_weights = false;
    int seq_len = 64;
    int stride = 0; // 0: блоки без перекриття
    int dim = 64;
    int batch_size = 64;
    int epochs = 25;
    int gen_len = 80;
    float lr = 0.05f;
};

inline TrainCliConfig parse_cli(int argc, char** argv) {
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
        !std::isfinite(cfg.lr) || cfg.lr < 0 || cfg.weights_path.empty() || cfg.stride < 0)
        throw std::invalid_argument("invalid training arguments");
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
                     "  hlrc      Without arguments, run the level-by-level benchmarks\n";
        return 0;
    }
    if (!command.empty() && command.front() != '-') {
        auto options = run_config::expand(argc, argv);
        std::vector<char*> args;
        for (auto& option : options) args.push_back(option.data());
        return modern::run(args.size(), args.data());
    }
    if (argc > 1) return modern::run(argc, argv);
    benchmarks();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "HLRC: " << e.what() << '\n';
    return 1;
}

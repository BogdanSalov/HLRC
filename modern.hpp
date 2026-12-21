#pragma once
#include <deque>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define HLRC_X86
#endif

namespace modern {
using V = std::vector<float>;
using IDs = std::vector<int>;
#ifdef HLRC_X86
__attribute__((target("avx2"))) inline float avx(const float *a, const float *b, int n) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    return std::accumulate(lanes, lanes + 8, std::inner_product(a + i, a + n, b + i, 0.f));
}
#endif
inline float dot(const float *a, const float *b, int n) {
#ifdef HLRC_X86
    if (__builtin_cpu_supports("avx2"))
        return avx(a, b, n);
#endif
    return std::inner_product(a, a + n, b, 0.f);
}
inline float norm(const V &x) { return std::sqrt(dot(x.data(), x.data(), x.size())); }

// Quantize the log first, then compensate its actual rounding error.
template <class F> struct Signed {
    F logmag, residual;
    int8_t sign;
    explicit Signed(float x) : logmag(0), residual(F(x)), sign(0) {
        if (std::abs(x) < 1e-7f || std::abs(x) > 60000)
            return;
        sign = x > 0 ? 1 : -1;
        logmag = F(std::log(std::abs(x)));
        residual = F(x - core());
    }
    float core() const { return sign * std::exp(float(logmag)); }
    float value() const { return core() + float(residual); }
    float plus(Signed b) const {
        if (!sign || !b.sign)
            return value() + b.value();
        if (logmag < b.logmag)
            return b.plus(*this);
        double delta = double(b.logmag) - double(logmag);
        double corr = sign == b.sign ? std::log1p(std::exp(delta))
                                     : (delta == 0 ? -INFINITY : std::log(-std::expm1(delta)));
        return sign * std::exp(double(logmag) + corr) + (double(residual) + double(b.residual));
    }
};
template <class F> V decode(const V &x) {
    V result;
    result.reserve(x.size());
    for (float z : x)
        result.push_back(Signed<F>(z).value());
    return result;
}

// Work-efficient inclusive scan of affine maps, with initial state folded into leaf zero.
inline std::vector<V> scan(const std::vector<V> &x, const V &decay, const V &initial, bool parallel) {
    int n = x.size(), d = decay.size();
    std::vector<V> b(n, V(d)), a(parallel ? n : 0, decay);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < d; ++j) {
            b[i][j] = (1 - decay[j]) * x[i][j];
            if (!parallel || !i)
                b[i][j] += decay[j] * (i ? b[i - 1][j] : initial[j]);
        }
    if (!parallel)
        return b;
    auto merge = [&](int i, int k) {
        for (int j = 0; j < d; ++j) {
            b[i][j] += a[i][j] * b[i - k][j];
            a[i][j] *= a[i - k][j];
        }
    };
    int top = 1;
    while (top < n)
        top *= 2;
#ifdef _OPENMP
#pragma omp parallel if (n >= 32)
#endif
    {
        for (int k = 1; k < n; k *= 2) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 2 * k - 1; i < n; i += 2 * k)
                merge(i, k);
        }
        for (int k = top / 2; k; k /= 2) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 3 * k - 1; i < n; i += 2 * k)
                merge(i, k);
        }
    }
    return b;
}

struct Config {
    int d = 32, anchors = 4, levels = 4, lo = 2, hi = 16, threads = 4;
    float tol = 1e-4f, beta = .5f;
    bool half = false, parallel = true, carry = true, multi = true, static_keys = false, log = true;
    std::string kind = "hlrc";
};
struct Param {
    V w, g, cache;
    Param(int n, std::mt19937 &rng, float sd) : w(n), g(n) {
        std::normal_distribution<float> dist(0, sd);
        if (sd)
            for (float &z : w)
                z = dist(rng);
    }
    void refresh(const Config &c) {
        std::fill(g.begin(), g.end(), 0);
        cache = w;
        if (!c.log || c.kind != "hlrc")
            return;
#ifdef __FLT16_MANT_DIG__
        if (c.half) {
            cache = decode<_Float16>(w);
            return;
        }
#else
        if (c.half)
            throw std::runtime_error("FP16 unsupported");
#endif
        cache = decode<float>(w);
    }
};

// Vector reverse-mode tape. Node indices remain valid when storage grows.
struct Tape {
    struct Node {
        V x, g;
    };
    std::deque<Node> nodes;
    std::vector<std::function<void()>> ops;
    size_t used = 0;
    Tape() = default;
    Tape(const Tape &) = delete;
    Tape &operator=(const Tape &) = delete;
    void reset() {
        used = 0;
        ops.clear();
    }
    int put(const V &v) {
        if (used == nodes.size())
            nodes.emplace_back();
        auto &p = nodes[used];
        p.x = v;
        p.g.assign(v.size(), 0);
        return used++;
    }
    V &x(int i) { return nodes[i].x; }
    V &g(int i) { return nodes[i].g; }
    void back() {
        for (auto it = ops.rbegin(); it != ops.rend(); ++it)
            (*it)();
    }
    int row(Param &p, int i, int d) {
        int u = put(V(p.cache.begin() + i * d, p.cache.begin() + (i + 1) * d));
        ops.emplace_back([=, &p] {
            for (int j = 0; j < d; ++j)
                p.g[i * d + j] += g(u)[j];
        });
        return u;
    }
    int linear(Param &p, int a) {
        int d = x(a).size(), m = p.w.size() / d;
        V y(m);
        for (int i = 0; i < m; ++i)
            y[i] = dot(&p.cache[i * d], x(a).data(), d);
        int u = put(y);
        ops.emplace_back([=, &p] {
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < d; ++j) {
                    g(a)[j] += g(u)[i] * p.cache[i * d + j];
                    p.g[i * d + j] += g(u)[i] * x(a)[j];
                }
        });
        return u;
    }
    int add(int a, int b, float l = 1, float r = 1) {
        V y = x(a);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] = l * y[i] + r * x(b)[i];
        int u = put(y);
        ops.emplace_back([=] {
            for (size_t i = 0; i < g(u).size(); ++i) {
                g(a)[i] += l * g(u)[i];
                g(b)[i] += r * g(u)[i];
            }
        });
        return u;
    }
    int mul(int a, int b) {
        V y = x(a);
        for (size_t i = 0; i < y.size(); ++i)
            y[i] *= x(b)[i];
        int u = put(y);
        ops.emplace_back([=] {
            for (size_t i = 0; i < g(u).size(); ++i) {
                g(a)[i] += x(b)[i] * g(u)[i];
                g(b)[i] += x(a)[i] * g(u)[i];
            }
        });
        return u;
    }
    int act(int a, bool sigmoid = false) {
        V y = x(a);
        for (auto &z : y)
            z = sigmoid ? 1 / (1 + std::exp(-z)) : std::tanh(z);
        int u = put(y);
        ops.emplace_back([=] {
            for (size_t i = 0; i < g(u).size(); ++i) {
                float v = x(u)[i];
                g(a)[i] += g(u)[i] * (sigmoid ? v * (1 - v) : 1 - v * v);
            }
        });
        return u;
    }
    // Sparse tanh attention or dense causal softmax for the Transformer control.
    int attend(int q, IDs keys, IDs values, bool sparse) {
        int d = x(q).size();
        float scale = 1 / std::sqrt(float(d));
        V w, y(d);
        for (int k : keys)
            w.push_back(dot(x(q).data(), x(k).data(), d) * scale);
        if (sparse)
            for (float &z : w)
                z = .25f * std::tanh(z);
        else {
            float m = *std::max_element(w.begin(), w.end()), s = 0;
            for (float &z : w)
                s += (z = std::exp(z - m));
            for (float &z : w)
                z /= s;
        }
        for (size_t i = 0; i < w.size(); ++i)
            for (int j = 0; j < d; ++j)
                y[j] += w[i] * x(values[i])[j];
        int u = put(y);
        ops.emplace_back([=] {
            float avg = dot(g(u).data(), x(u).data(), d);
            for (size_t i = 0; i < w.size(); ++i) {
                float dw = dot(g(u).data(), x(values[i]).data(), d);
                float ds = scale * (sparse ? dw * (.25f - 4 * w[i] * w[i]) : w[i] * (dw - avg));
                for (int j = 0; j < d; ++j) {
                    g(q)[j] += ds * x(keys[i])[j];
                    g(keys[i])[j] += ds * x(q)[j];
                    g(values[i])[j] += w[i] * g(u)[j];
                }
            }
        });
        return u;
    }
};
struct State {
    V h;
    std::vector<std::pair<float, V>> keys;
    explicit State(int d) : h(d) {}
};

struct Model : Tape {
    Config c;
    int d;
    size_t iterations = 0;
    V decay;
    std::deque<Param> p;
    Model(Config cfg, std::mt19937 &rng) : c(cfg), d(c.d) {
        if (d < 1 || d > 2048 || c.anchors < 0 || c.levels < 0 || c.levels > 20 || c.lo < 1 ||
            c.hi < c.lo || c.hi > 512 || !(c.tol >= 0) || !(c.beta >= 0 && c.beta <= 1))
            throw std::invalid_argument("model dimensions");
        decay.assign(d, .85f);
        for (int j = 0; j < d && c.multi; ++j)
            decay[j] = std::exp(-1 / std::exp(std::log(4.) + std::log(16384.) * j / std::max(1, d - 1)));
        for (int i = 0; i < 2; ++i)
            p.emplace_back(256 * d, rng, .08f);
        int count = c.kind == "hlrc"          ? 2
                    : c.kind == "rnn"         ? 2
                    : c.kind == "gru"         ? 6
                    : c.kind == "transformer" ? 6
                                              : 0;
        if (!count)
            throw std::invalid_argument("unknown model");
        for (int i = 0; i < count; ++i)
            p.emplace_back(d * d, rng, .6f / std::sqrt(float(d)));
        if (c.kind == "hlrc")
            p.emplace_back(d, rng, 0);
        update(0);
    }
    void update(float lr) {
        for (auto &v : p)
            for (size_t j = 0; j < v.w.size(); ++j) {
                v.w[j] -= std::clamp(lr * v.g[j], -5.f, 5.f);
                if (!std::isfinite(v.w[j]))
                    throw std::runtime_error("nonfinite weight");
            }
        if (c.kind == "hlrc") {
            // ||W||2 <= sqrt(||W||1 ||W||inf).
            V col(d);
            float maxrow = 0;
            for (int i = 0; i < d; ++i) {
                float row_sum = 0;
                for (int j = 0; j < d; ++j) {
                    float z = std::abs(p[2].w[i * d + j]);
                    col[j] += z;
                    row_sum += z;
                }
                maxrow = std::max(maxrow, row_sum);
            }
            float bound = std::sqrt(maxrow * *std::max_element(col.begin(), col.end()));
            if (bound > .98f)
                for (float &w : p[2].w)
                    w *= .98f / bound;
        }
        for (auto &v : p)
            v.refresh(c);
    }
    IDs recurrence(const IDs &inputs, const V &initial) {
        std::vector<V> data;
        for (int a : inputs)
            data.push_back(x(a));
        IDs states;
        for (auto &v : scan(data, decay, initial, c.parallel))
            states.push_back(put(v));
        ops.emplace_back([=] {
            for (int t = int(states.size()) - 1; t >= 0; --t)
                for (int j = 0; j < d; ++j) {
                    float grad = g(states[t])[j];
                    g(inputs[t])[j] += (1 - decay[j]) * grad;
                    if (t)
                        g(states[t - 1])[j] += decay[j] * grad;
                }
        });
        return states;
    }
    int solve(int a, int bias) {
        int z = a;
        for (int i = 1; i <= c.hi; ++i) {
            int next = add(z, act(add(add(linear(p[2], z), a), bias)), .65f, .35f);
            V delta = x(next);
            for (int j = 0; j < d; ++j)
                delta[j] -= x(z)[j];
            ++iterations;
            bool done = i >= c.lo && norm(delta) < c.tol * (norm(x(z)) + 1e-8f);
            z = next;
            if (done)
                break;
        }
        return z;
    }
    void refine(IDs &y, int step) {
        if (!step)
            return;
        // Each destination has one distinct predecessor at this resolution.
        IDs src, old, out;
        for (int t = step; t < int(y.size()); t += 2 * step) {
            src.push_back(y[t - step]);
            old.push_back(y[t]);
            y[t] = put(V(d));
            out.push_back(y[t]);
        }
        int count = out.size();
        std::vector<V> values(count, V(d));
#ifdef _OPENMP
#pragma omp parallel for if (count >= 32 && c.parallel)
#endif
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < d; ++j) {
                float v = std::tanh(dot(&p[3].cache[j * d], x(src[i]).data(), d));
                values[i][j] = v;
                x(out[i])[j] = (1 - c.beta) * x(old[i])[j] + c.beta * v;
            }
        }
        ops.emplace_back([=, values = std::move(values)] {
            for (int i = 0; i < count; ++i)
                for (int j = 0; j < d; ++j) {
                    float u = g(out[i])[j], v = values[i][j];
                    g(old[i])[j] += (1 - c.beta) * u;
                    float grad = u * c.beta * (1 - v * v);
                    for (int k = 0; k < d; ++k) {
                        p[3].g[j * d + k] += grad * x(src[i])[k];
                        g(src[i])[k] += grad * p[3].cache[j * d + k];
                    }
                }
        });
        refine(y, step / 2);
    }
    IDs full(const IDs &input, State &state) {
        auto states = recurrence(input, state.h);
        std::vector<std::pair<float, int>> bank;
        for (auto &k : state.keys)
            bank.emplace_back(k.first, put(k.second));
        int bias = row(p[4], 0, d);
        IDs y;
        for (size_t t = 0; t < input.size(); ++t) {
            int a = input[t];
            const V &prev = t ? x(states[t - 1]) : state.h;
            V diff = x(a);
            for (int j = 0; j < d; ++j)
                diff[j] -= prev[j];
            float score = norm(diff) / (norm(prev) + 1e-6f);
            if (c.anchors) {
                if (c.static_keys && int(bank.size()) == c.anchors)
                    bank.pop_back();
                bank.emplace_back(score, a);
                if (!c.static_keys && int(bank.size()) > c.anchors)
                    bank.erase(std::min_element(bank.begin(), bank.end()));
            }
            IDs keys;
            for (auto k : bank)
                keys.push_back(k.second);
            int h = add(states[t], a, 1, .5f);
            // Same derivative as addition. FP16 uses straight-through rounding.
            if (c.log)
                for (int j = 0; j < d; ++j) {
                    float u = x(states[t])[j], v = .5f * x(a)[j];
#ifdef __FLT16_MANT_DIG__
                    if (c.half)
                        x(h)[j] = Signed<_Float16>(u).plus(Signed<_Float16>(v));
                    else
#endif
                        x(h)[j] = Signed<float>(u).plus(Signed<float>(v));
                }
            if (!keys.empty())
                h = add(h, attend(a, keys, keys, true));
            y.push_back(solve(h, bias));
        }
        state.h = x(states.back());
        state.keys.clear();
        for (auto k : bank)
            state.keys.emplace_back(k.first, x(k.second));
        if (c.levels)
            refine(y, 1 << (c.levels - 1));
        return y;
    }
    IDs control(const IDs &input, State &state) {
        IDs out, keys, vals;
        int h = put(state.h);
        for (int a : input) {
            if (c.kind == "transformer") {
                V pos(d);
                for (int j = 0; j < d; ++j)
                    pos[j] = .1f * std::sin(out.size() / std::pow(10000., 2 * (j / 2) / double(d)) +
                                            (j % 2) * 1.57079633);
                a = add(a, put(pos));
                keys.push_back(linear(p[3], a));
                vals.push_back(linear(p[4], a));
                h = add(a, linear(p[5], attend(linear(p[2], a), keys, vals, false)));
                h = add(h, linear(p[7], act(linear(p[6], h))));
            } else if (c.kind == "gru") {
                int r = act(add(linear(p[2], a), linear(p[3], h)), true);
                int z = act(add(linear(p[4], a), linear(p[5], h)), true);
                int v = act(add(linear(p[6], a), linear(p[7], mul(r, h))));
                h = add(v, mul(z, add(h, v, 1, -1)));
            } else
                h = act(add(linear(p[2], a), linear(p[3], h)));
            out.push_back(h);
        }
        state.h = x(h);
        return out;
    }
    IDs forward(std::string_view bytes, State &state) {
        if (bytes.empty())
            throw std::invalid_argument("empty block");
        reset();
        IDs inputs;
        for (unsigned char ch : bytes)
            inputs.push_back(row(p[0], ch, d));
        auto y = c.kind == "hlrc" ? full(inputs, state) : control(inputs, state);
        for (int &a : y)
            a = linear(p[1], a);
        return y;
    }
    double block(std::string_view bytes, State &state, bool train) {
        if (bytes.size() < 2)
            throw std::invalid_argument("short block");
        auto logits = forward(bytes.substr(0, bytes.size() - 1), state);
        double loss = 0;
        for (size_t t = 0; t < logits.size(); ++t) {
            int u = logits[t], target = uint8_t(bytes[t + 1]);
            float m = *std::max_element(x(u).begin(), x(u).end());
            double sum = 0;
            for (int i = 0; i < 256; ++i)
                sum += (g(u)[i] = std::exp(x(u)[i] - m));
            loss += m - x(u)[target] + std::log(sum);
            for (float &z : g(u))
                z /= sum;
            g(u)[target] -= 1;
        }
        if (!std::isfinite(loss))
            throw std::runtime_error("nonfinite loss");
        if (train)
            back();
        return loss;
    }
    double epoch(std::string_view data, int len, int batch, float lr, bool train) {
        if (data.size() < 2 || len < 1 || batch < 1)
            throw std::invalid_argument("epoch dimensions");
        State state(d);
        double loss = 0;
        size_t tokens = 0;
        for (size_t i = 0, n = 0; i + 1 < data.size(); i += len) {
            if (!c.carry)
                state = State(d);
            auto chunk = data.substr(i, size_t(len) + 1);
            loss += block(chunk, state, train);
            tokens += chunk.size() - 1;
            if (train && (++n == size_t(batch) || i + chunk.size() == data.size())) {
                update(lr / tokens);
                tokens = n = 0;
            }
        }
        return loss / (data.size() - 1);
    }
    std::string generate(std::string prompt, int len, int count, std::mt19937 &rng) {
        if (len < 1)
            throw std::invalid_argument("context length");
        State state(d);
        std::string context = prompt.empty() ? std::string(1, '\0') : prompt;
        size_t start = 0;
        for (int i = 0; i < count; ++i) {
            while (context.size() - start > size_t(len)) {
                if (c.carry)
                    forward(std::string_view(context).substr(start, len), state);
                start += len;
            }
            State tmp = state;
            int u = forward(std::string_view(context).substr(start), tmp).back();
            V w = x(u);
            float m = *std::max_element(w.begin(), w.end());
            for (auto &z : w)
                z = std::exp(z - m);
            char ch = char(std::discrete_distribution<int>(w.begin(), w.end())(rng));
            context += ch;
            prompt += ch;
        }
        return prompt;
    }
    std::string header(int len) const {
        std::ostringstream s;
        s << "HLRC2 " << c.kind << " " << d << " " << len << " " << c.anchors << " " << c.levels << " "
          << c.lo << " " << c.hi << " " << std::setprecision(9) << c.tol << " " << c.beta << " "
          << c.multi << c.static_keys << c.carry << c.half << c.log;
        return s.str();
    }
    void weights(const std::string &path, int len, bool load) {
        if (load) {
            std::ifstream f(path, std::ios::binary);
            std::string h;
            if (!std::getline(f, h) || h != header(len))
                throw std::runtime_error("incompatible weights/config");
            auto tmp = p;
            for (auto &v : tmp) {
                if (!f.read(reinterpret_cast<char *>(v.w.data()), v.w.size() * sizeof(float)) ||
                    !std::all_of(v.w.begin(), v.w.end(), [](float z) { return std::isfinite(z); }))
                    throw std::runtime_error("corrupt weights");
            }
            if (f.peek() != EOF)
                throw std::runtime_error("trailing weights");
            p.swap(tmp);
            update(0);
        } else {
            std::ofstream f(path, std::ios::binary);
            f.exceptions(std::ios::badbit | std::ios::failbit);
            f << header(len) << '\n';
            for (auto &v : p)
                f.write(reinterpret_cast<char *>(v.w.data()), v.w.size() * sizeof(float));
            f.close();
        }
    }
    size_t capacity_bytes() const {
        size_t n = 0;
        for (auto &v : p)
            n += v.w.capacity() + v.g.capacity() + v.cache.capacity();
        for (auto &v : nodes)
            n += v.x.capacity() + v.g.capacity();
        return n * sizeof(float);
    }
};

inline int run(int argc, char **argv) {
    Config c;
    bool compare = false, explicit_path = false;
    std::vector<char *> args{argv[0]};
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::invalid_argument(k);
            return argv[i];
        };
        auto numeric = [&](auto &dst) {
            std::string s = value();
            size_t used = 0;
            if constexpr (std::is_same_v<decltype(dst), int &>)
                dst = std::stoi(s, &used);
            else
                dst = std::stof(s, &used);
            if (used != s.size() || !std::isfinite(dst))
                throw std::invalid_argument(k);
        };
        if (k == "--compare")
            compare = true;
        else if (k == "--model")
            c.kind = value();
        else if (k == "--half")
            c.half = true;
        else if (k == "--no-log")
            c.log = false;
        else if (k == "--serial")
            c.parallel = false;
        else if (k == "--reset")
            c.carry = false;
        else if (k == "--single-scale")
            c.multi = false;
        else if (k == "--static")
            c.static_keys = true;
        else if (k == "--levels")
            numeric(c.levels);
        else if (k == "--anchors")
            numeric(c.anchors);
        else if (k == "--min-iters")
            numeric(c.lo);
        else if (k == "--max-iters")
            numeric(c.hi);
        else if (k == "--tol")
            numeric(c.tol);
        else if (k == "--beta")
            numeric(c.beta);
        else if (k == "--threads")
            numeric(c.threads);
        else if (k == "--stride")
            throw std::invalid_argument("use --legacy for overlapping blocks");
        else {
            args.push_back(argv[i]);
            if (k == "--weights")
                explicit_path = true;
            if (k != "--no-bench" && k != "--load-weights") {
                value();
                args.push_back(argv[i]);
            }
        }
    }
    auto cfg = hlrc::parse_cli(args.size(), args.data());
    if (!c.log && c.half)
        throw std::invalid_argument("--half requires log arithmetic");
    if (c.threads < 1 || c.threads > 256 || cfg.dim > 2048 || cfg.seq_len > 1048576 ||
        (compare && cfg.load_weights))
        throw std::invalid_argument("invalid modern options");
#ifdef _OPENMP
    omp_set_num_threads(c.threads);
#endif
    auto data = hlrc::read_file_bytes(cfg.corpus_path);
    if (data.size() < (compare ? 20u : 2u))
        throw std::invalid_argument("missing or short corpus");
    c.d = cfg.dim;
    std::vector<std::string> kinds{c.kind};
    if (compare)
        kinds = {"hlrc", "rnn", "gru", "transformer"};
    size_t split = compare ? data.size() - data.size() / 10 : data.size();
    std::string_view all(data);
    for (auto kind : kinds) {
        c.kind = kind;
        std::mt19937 rng(42);
        Model model(c, rng);
        std::string path = explicit_path ? cfg.weights_path : kind + "_v2.bin";
        if (!compare && std::filesystem::exists(path) &&
            std::filesystem::equivalent(path, cfg.corpus_path))
            throw std::invalid_argument("weights path points to corpus");
        if (cfg.load_weights)
            model.weights(path, cfg.seq_len, true);
        auto start = hlrc::Clock::now();
        for (int ep = 0; ep < cfg.epochs; ++ep) {
            double loss = model.epoch(all.substr(0, split), cfg.seq_len, cfg.batch_size, cfg.lr, true);
            if (!compare)
                std::cout << "epoch=" << ep + 1 << " loss=" << loss << '\n';
        }
        double seconds = std::chrono::duration<double>(hlrc::Clock::now() - start).count();
        size_t params = 0;
        for (auto &v : model.p)
            params += v.w.size();
        std::cout << kind << " params=" << params << " buffer_bytes=" << model.capacity_bytes()
                  << " train_Bps=" << double(split - 1) * cfg.epochs / std::max(seconds, 1e-9);
        if (compare) {
            double loss = model.epoch(all.substr(split), cfg.seq_len, 1, 0, false);
            std::cout << " validation_bits_per_byte=" << loss / std::log(2.) << '\n';
        } else {
            if (cfg.epochs)
                model.weights(path, cfg.seq_len, false);
            std::cout << "\n" << model.generate(cfg.prompt, cfg.seq_len, cfg.gen_len, rng) << "\n";
        }
    }
    return 0;
}
} // namespace modern

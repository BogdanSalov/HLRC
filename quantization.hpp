#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace modern::quant {
constexpr size_t block = 64;
inline bool valid(int bits) {
    return bits == 32 || bits == 16 || bits == 8 || bits == 6 || bits == 4 || bits == 3 || bits == 2;
}
inline std::string name(int bits) { return bits == 32 ? "fp32" : "int" + std::to_string(bits); }
inline int parse(const std::string &s) {
    for (int bits : {2, 3, 4, 6, 8, 16, 32})
        if (s == name(bits))
            return bits;
    throw std::invalid_argument("weight-type expects fp32, int16, int8, int6, int4, int3 or int2");
}
inline size_t bytes(size_t n, int bits) {
    return bits == 32 ? n * 4 : ((n + block - 1) / block) * 4 + (n * bits + 7) / 8;
}
// Each tensor starts a fresh block. Store absolute maximum, then signed codes
// (two's complement, low bits first). The most negative code is reserved.
inline float unpack(int q, int limit, float peak) { return float(double(q) * peak / limit); }
inline void encode(const std::vector<float> &w, int bits, std::ostream *out, std::vector<float> *cache) {
    if (!valid(bits) || bits == 32)
        throw std::invalid_argument("expected integer weight type");
    const int limit = (1 << (bits - 1)) - 1;
    const unsigned mask = (1u << bits) - 1;
    for (size_t start = 0; start < w.size(); start += block) {
        size_t n = std::min(block, w.size() - start);
        float peak = 0;
        for (size_t i = 0; i < n; ++i) {
            float x = w[start + i];
            if (!std::isfinite(x))
                throw std::runtime_error("nonfinite weight");
            peak = std::max(peak, std::abs(x));
        }
        if (out)
            out->write(reinterpret_cast<const char *>(&peak), 4);
        unsigned acc = 0, used = 0;
        for (size_t i = 0; i < n; ++i) {
            int q = peak == 0 ? 0 : int(std::round(double(w[start + i]) * limit / peak));
            if (cache)
                (*cache)[start + i] = unpack(q, limit, peak);
            if (out) {
                acc |= (unsigned(q) & mask) << used;
                used += bits;
                while (used >= 8) {
                    out->put(char(acc & 255));
                    used -= 8;
                    acc >>= 8;
                }
            }
        }
        if (out && used)
            out->put(char(acc));
    }
}
inline void read(std::istream &in, std::vector<float> &w, int bits) {
    if (!valid(bits) || bits == 32)
        throw std::invalid_argument("expected integer weight type");
    const int limit = (1 << (bits - 1)) - 1;
    const unsigned mask = (1u << bits) - 1;
    for (size_t start = 0; start < w.size(); start += block) {
        size_t n = std::min(block, w.size() - start);
        float peak;
        if (!in.read(reinterpret_cast<char *>(&peak), 4) || !std::isfinite(peak) || peak < 0)
            throw std::runtime_error("invalid quantization scale");
        unsigned acc = 0, used = 0;
        bool full = false;
        for (size_t i = 0; i < n; ++i) {
            while (used < unsigned(bits)) {
                int b = in.get();
                if (b < 0)
                    throw std::runtime_error("truncated integer weights");
                acc |= unsigned(b) << used;
                used += 8;
            }
            int q = int(acc & mask);
            acc >>= bits;
            used -= bits;
            if (q > limit)
                q -= 1 << bits;
            if (q < -limit || (!peak && q))
                throw std::runtime_error("invalid integer weight");
            full |= std::abs(q) == limit;
            w[start + i] = unpack(q, limit, peak);
        }
        if (acc || (peak && !full))
            throw std::runtime_error("invalid packed block");
    }
}
} // namespace modern::quant

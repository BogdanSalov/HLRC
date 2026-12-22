#pragma once
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace modern {
struct Training {
    float clip = 0;
    int warmup = 0, warmed = 0, patience = 0, stale = 0;
    double best = -1;
    uint64_t dataset = 0;

    bool active() const { return clip || warmup || patience || best >= 0; }
    void validate() const {
        if (!std::isfinite(clip) || clip < 0 || warmup < 0 || warmed < 0 || warmed > warmup ||
            patience < 0 || stale < 0 || !std::isfinite(best) || (best < 0 && best != -1))
            throw std::invalid_argument("invalid warmup, gradient clipping or stopping state");
    }
    float rate(float lr) const { return warmed < warmup ? lr * (float(warmed + 1) / warmup) : lr; }
    bool observe(double loss, uint64_t id) {
        if (dataset != id || best < 0 || loss < best) {
            dataset = id;
            best = loss;
            stale = 0;
            return true;
        }
        if (stale < INT_MAX)
            ++stale;
        return false;
    }
};

// Interpolated byte counts. Orders 0..3 share the same validation targets.
inline void ngrams(std::string_view train, std::string_view valid) {
    std::vector<double> prob(valid.size() - 1, 1. / 256);
    for (int n = 0; n <= 3; ++n) {
        std::unordered_map<uint32_t, size_t> counts, totals;
        uint32_t mask = (1u << (8 * n)) - 1, ctx = 0;
        for (size_t i = 0; i < train.size(); ++i) {
            uint32_t pair = (ctx << 8) | uint8_t(train[i]);
            if (i >= size_t(n)) {
                ++counts[pair];
                ++totals[ctx];
            }
            ctx = pair & mask;
        }
        ctx = 0;
        double loss = 0;
        for (size_t i = 0; i < valid.size(); ++i) {
            uint32_t pair = (ctx << 8) | uint8_t(valid[i]);
            if (i) {
                double &p = prob[i - 1];
                if (i >= size_t(n)) {
                    auto num = counts.find(pair), den = totals.find(ctx);
                    if (den != totals.end())
                        p = ((num == counts.end() ? 0 : num->second) + 10 * p) / (den->second + 10.);
                }
                loss -= std::log(p);
            }
            ctx = pair & mask;
        }
        std::cout << "ngram=" << n + 1 << " val_loss=" << loss / prob.size() << '\n';
    }
}
} // namespace modern

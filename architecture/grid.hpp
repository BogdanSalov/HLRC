#pragma once
namespace modern::research {
// Online binary hierarchy. A boundary at t closes the segment ending at t-1.
// Higher levels contain only completed pairs. The original dyadic grid stays intact.
struct SegmentGrid {
    Vec sum;
    size_t length = 0;
    std::vector<Vec> levels;
    void step(const Vec &prev, const Vec &current, Vec &out, float threshold, int depth, Counters *s) {
        if (sum.empty()) {
            sum.resize(out.size());
            levels.resize(std::max(1, depth));
        }
        float change = 0, base = 0;
        for (size_t j = 0; j < sum.size(); ++j) {
            float diff = current[j] - prev[j];
            change += diff * diff;
            base += current[j] * current[j] + prev[j] * prev[j];
        }
        if (length && (change > threshold * threshold * base || length >= 64)) {
            if (s)
                ++s->boundaries;
            Vec carry = sum;
            for (float &v : carry)
                v /= length;
            for (size_t k = 0; k < levels.size(); ++k) {
                auto &level = levels[k];
                if (level.empty() || k + 1 == levels.size()) {
                    level = std::move(carry);
                    break;
                }
                for (size_t j = 0; j < sum.size(); ++j)
                    carry[j] = .5f * (carry[j] + level[j]);
                level.clear();
            }
            length = 0;
            std::fill(sum.begin(), sum.end(), 0);
        }
        for (size_t j = 0; j < sum.size(); ++j)
            sum[j] += out[j];
        ++length;
        float gain = .2f;
        for (auto &level : levels)
            if (!level.empty()) {
                for (size_t j = 0; j < sum.size(); ++j)
                    out[j] += gain * level[j];
                gain *= .5f;
            }
    }
};
} // namespace modern::research

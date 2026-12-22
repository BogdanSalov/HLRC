#pragma once
namespace modern::research {
using Vec = std::vector<float>;
inline float cosine(const Vec &a, const Vec &b) {
    float ab = 0, aa = 0, bb = 0;
    for (size_t j = 0; j < a.size(); ++j) {
        ab += a[j] * b[j];
        aa += a[j] * a[j];
        bb += b[j] * b[j];
    }
    return ab / std::sqrt(aa * bb + 1e-16f);
}
// Only the previous query may be paired with the newly observed embedding.
// Dictionary operations are non-parametric and detached from the training tape.
struct Transitions {
    struct Entry {
        Vec key, value;
    };
    std::vector<Entry> entries;
    int pending = -1;
    size_t cursor = 0;
    bool started = false;
    void update(const Vec &prev, const Vec &current, const Vec &observed, Vec &result, int slots,
                Counters *s) {
        if (started) {
            if (pending >= 0) {
                auto &v = entries[pending].value;
                for (size_t j = 0; j < v.size(); ++j)
                    v[j] += .3f * (observed[j] - v[j]);
            } else {
                if (int(entries.size()) < slots)
                    entries.push_back({prev, observed});
                else
                    entries[cursor++ % slots] = {prev, observed};
                if (s)
                    ++s->writes;
            }
        }
        started = true;
        pending = -1;
        float high = .9f, total = 0;
        std::array<float, 256> w;
        for (size_t i = 0; i < entries.size(); ++i) {
            float sim = cosine(current, entries[i].key);
            if (sim > high) {
                pending = int(i);
                high = sim;
            }
            float r = std::max(0.f, sim - .5f);
            w[i] = r * r * r * r;
            total += w[i];
        }
        if (total > 0) {
            if (s && pending >= 0)
                ++s->hits;
            for (size_t i = 0; i < entries.size(); ++i)
                if (w[i]) {
                    float k = .35f * w[i] / (.001f + total);
                    for (size_t j = 0; j < result.size(); ++j)
                        result[j] += k * entries[i].value[j];
                }
        }
    }
};
} // namespace modern::research

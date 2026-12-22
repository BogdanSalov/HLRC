#pragma once
namespace modern::research {
struct AnchorUtility {
    struct Record {
        Vec predicted;
        float utility = 0, confidence = 0, usage = 0;
        size_t age = 0;
    };
    std::vector<Record> meta;
    int pending = -1;
    void observe(const Vec &a) {
        for (auto &r : meta) {
            ++r.age;
            r.usage *= .99f;
        }
        if (pending < 0)
            return;
        auto &r = meta[pending];
        if (r.predicted.empty())
            r.predicted = a;
        else {
            float reward = cosine(a, r.predicted);
            r.utility += .2f * (reward - r.utility);
            r.confidence += .1f * (1 - r.confidence);
            for (size_t j = 0; j < a.size(); ++j)
                r.predicted[j] += .2f * (a[j] - r.predicted[j]);
        }
        r.usage += .1f;
        pending = -1;
    }
    template <class Bank> int victim(const Bank &bank, float incoming, int exploration, Counters *s) {
        // Reserve a rolling exploration queue. Strong exploratory keys may displace
        // a weaker short-term key. Protect the strongest quarter by utility.
        int n = bank.size(), e = std::min(exploration, n / 2), keep = n / 4;
        auto score = [&](int i) {
            const auto &r = meta[i];
            return bank[i].first + .6f * r.utility + .2f * r.confidence + .15f * r.usage - .001f * r.age;
        };
        auto benefit = [&](int i) {
            return meta[i].utility * meta[i].confidence + .05f * meta[i].usage;
        };
        int low = -1;
        for (int i = 0; i < n - e; ++i) {
            int rank = 0;
            for (int j = 0; j < n - e && rank < keep; ++j)
                if (benefit(j) > benefit(i) || (benefit(j) == benefit(i) && j < i))
                    ++rank;
            if (rank < keep && benefit(i) > 0) {
                if (s)
                    ++s->protected_keys;
                continue;
            }
            if (low < 0 || score(i) < score(low))
                low = i;
        }
        if (e)
            return low < 0 || score(n - e) < score(low) ? n - e : low;
        return low < 0 || score(low) > incoming ? -1 : low;
    }
    template <class Tape, class Bank> void query(Tape &t, const Bank &bank, const Vec &q) {
        float best = -2;
        for (size_t i = 0; i < bank.size(); ++i) {
            float r = cosine(q, t.x(bank[i].second));
            if (r > best) {
                best = r;
                pending = i;
            }
        }
    }
};
} // namespace modern::research

#pragma once
#include <algorithm>
#include <iomanip>
#include <array>
#include <map>
#include <sstream>
#include <cstdint>
#include <cmath>
#include <stdexcept>

namespace modern::research {
enum Feature : unsigned {
    Phase = 1,
    Error = 2,
    Transition = 4,
    Utility = 8,
    Quadratic = 16,
    Grid = 32,
    Hypotheses = 64,
    Adaptive = 128,
    Anderson = 256,
    Associative = 512,
    Shift = 1024,
    // Every feature bit. The two solver bits are selected through "solver", not as switches.
    All = 2047
};
inline constexpr std::array<const char *, 11> names = {
    "phase-memory", "prediction-error-memory", "transition-memory", "anchor-utility",
    "second-order", "dynamic-multigrid",       "hypothesis-memory", "adaptive",
    "anderson",     "associative-memory",      "byte-shift"};
inline constexpr std::array<const char *, 11> settings = {
    "phase-channels", "error-decay",    "transition-slots",   "anchor-exploration", "second-order-gain",
    "solver",         "solver-history", "boundary-threshold", "hypothesis-dim",     "error-gain",
    "associative-heads"};
// Index of an on/off switch in names, or -1 for solver parts and unknown keys.
inline int switch_index(const std::string &key) {
    auto it = std::find(names.begin(), names.end(), key);
    int i = it - names.begin();
    return it == names.end() || (1u << i) == Adaptive || (1u << i) == Anderson ? -1 : i;
}
// Switches that add trainable tensors: a checkpoint can turn them off, never on.
inline constexpr unsigned trainable = Associative | Shift;
inline bool option(const std::string &key) {
    return switch_index(key) >= 0 || std::find(settings.begin(), settings.end(), key) != settings.end();
}
struct Options {
    unsigned mask = 0;
    int channels = 0, slots = 16, exploration = 4, history = 3, width = 8, heads = 4;
    float rho = .85f, gain = .15f, threshold = .32f, error_gain = .25f;
    bool on(Feature f) const { return mask & f; }
    int phase_dim(int d) const {
        return on(Phase) ? (channels ? channels : std::min(32, d - d % 2)) : 0;
    }
    std::string label() const {
        std::string s;
        for (size_t i = 0; i < names.size(); ++i)
            if (mask & (1u << i)) {
                if (!s.empty())
                    s += "+";
                s += names[i];
            }
        return s.empty() ? "baseline" : s;
    }
    void validate(int d) const {
        if (mask > All || heads < 1 || (on(Associative) && d % heads) || channels < 0 || channels % 2 || (on(Phase) && (d < 2 || channels > d)) ||
            slots < 1 || slots > 256 || exploration < 0 || exploration > 256 || history < 2 ||
            history > 3 || width < 1 || width > 64 || !(rho >= 0 && rho < 1) ||
            !(gain >= 0 && gain <= 2) || !(threshold > 0 && threshold <= 1) ||
            !(error_gain >= 0 && error_gain <= 2))
            throw std::invalid_argument("invalid architecture settings (phase-channels must be even and "
                                        "fit dim, solver-history 2 or 3, associative-heads must divide dim)");
    }
    void apply(const std::map<std::string, std::string> &opts) {
        for (auto &[key, v] : opts) {
            if (int index = switch_index(key); index >= 0) {
                unsigned bit = 1u << index;
                if (v == "true" || v == "1")
                    mask |= bit;
                else if (v == "false" || v == "0")
                    mask &= ~bit;
                else
                    throw std::invalid_argument(key + " expects true or false");
                continue;
            }
            if (key == "solver") {
                mask &= ~(Adaptive | Anderson);
                if (v == "adaptive" || v == "hybrid")
                    mask |= Adaptive;
                if (v == "anderson" || v == "hybrid")
                    mask |= Anderson;
                if (v != "fixed" && !(mask & (Adaptive | Anderson)))
                    throw std::invalid_argument("solver expects fixed, adaptive, anderson or hybrid");
                continue;
            }
            std::istringstream in(v);
            if (key == "phase-channels")
                in >> channels;
            else if (key == "transition-slots")
                in >> slots;
            else if (key == "anchor-exploration")
                in >> exploration;
            else if (key == "solver-history")
                in >> history;
            else if (key == "hypothesis-dim")
                in >> width;
            else if (key == "error-decay")
                in >> rho;
            else if (key == "second-order-gain")
                in >> gain;
            else if (key == "boundary-threshold")
                in >> threshold;
            else if (key == "error-gain")
                in >> error_gain;
            else if (key == "associative-heads")
                in >> heads;
            else
                throw std::invalid_argument(key);
            if (!in || !in.eof())
                throw std::invalid_argument("invalid " + key);
        }
    }
    template <class Word, class Real> void write(Word word, Real real) const {
        word(mask);
        word(channels);
        word(slots);
        word(exploration);
        word(history);
        word(width);
        real(rho);
        real(gain);
        real(threshold);
        real(error_gain);
        word(heads);
    }
    template <class Integer, class Real> void read(Integer integer, Real real) {
        mask = integer();
        channels = integer();
        slots = integer();
        exploration = integer();
        history = integer();
        width = integer();
        rho = real();
        gain = real();
        threshold = real();
        error_gain = real();
        heads = integer();
    }
};
struct Counters {
    size_t tokens = 0, hits = 0, writes = 0, boundaries = 0, protected_keys = 0, renewals = 0;
    double error_sq = 0, quadratic_sq = 0, entropy = 0;
    std::string show(const Options &o, int dim) const {
        if (!o.mask || !tokens)
            return {};
        std::ostringstream s;
        s << std::setprecision(4);
        if (o.on(Phase))
            s << " phase_dim=" << o.phase_dim(dim);
        if (o.on(Error))
            s << " error_rms=" << std::sqrt(error_sq / tokens / dim);
        if (o.on(Quadratic))
            s << " interaction_rms=" << std::sqrt(quadratic_sq / tokens / dim);
        if (o.on(Transition))
            s << " transition_hit_pct=" << 100. * hits / tokens << " transition_writes=" << writes;
        if (o.on(Utility))
            s << " protected_keys=" << protected_keys;
        if (o.on(Grid))
            s << " segments=" << boundaries;
        if (o.on(Hypotheses))
            s << " hypothesis_entropy=" << entropy / tokens << " renewals=" << renewals;
        return s.str();
    }
};
} // namespace modern::research

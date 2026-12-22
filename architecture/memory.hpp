#pragma once
#include "transitions.hpp"
#include "hypotheses.hpp"
#include "grid.hpp"
#include "error.hpp"
#include "utility.hpp"
#include "second_order.hpp"
#include "phase.hpp"
#include "solver.hpp"
namespace modern::research {
struct Memory {
    ErrorMemory errors;
    AnchorUtility utility;
    Transitions transitions;
    Forecasts hypotheses;
    SegmentGrid grid;
    template <class Tape>
    int features(Tape &t, int a, int raw, int prev, int &error_id, const Options &o, Counters *s) {
        if (s)
            ++s->tokens;
        int cur = raw;
        if (o.on(Error)) {
            error_id = errors.update(t, a, prev, error_id, o, s);
            cur = t.add(raw, error_id, 1, o.error_gain);
        }
        if (o.on(Quadratic))
            cur = interact(t, cur, o.gain, s);
        if (o.on(Transition) || o.on(Hypotheses)) {
            if (cur == raw)
                cur = t.add(raw, a, 1, 0);
            // Keys are always the unmodified L1 states. No writes to previous tape nodes.
            if (o.on(Transition))
                transitions.update(t.x(prev), t.x(raw), t.x(a), t.x(cur), o.slots, s);
            if (o.on(Hypotheses))
                hypotheses.step(t.x(a), t.x(raw), t.x(cur), o.width, s);
        }
        return cur;
    }
};
} // namespace modern::research

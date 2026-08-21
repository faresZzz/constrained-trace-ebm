"""Exact symbolic oracle: `check(spec, trace) -> Verdict`.

Single deterministic pass, no learning, no torch. Order of checks, fixed
by the phase-1 design:

0. Validate first (PLAN.md "Trace semantics", PROTOCOL.md §1): `validate_spec`
   then `validate_trace` run before any semantic check, on every entry point
   below. States are then derived once via `fsm.derive_states` -- every
   downstream helper takes that derived `states` tuple, never `trace.states`.
   A trace's optional cached `states` is never itself consulted for the
   verdict; a disagreeing cache is a `ValidationError`, not a `"transition"`
   violation (that case is deleted from this module -- see `validate.py`).
1. Transition legality, over the whole trace. The first event undefined from
   the current state is a `"transition"` violation at that step, found via
   `fsm.first_undefined_index(states)`. If any such step exists, it is
   returned immediately -- properties are not evaluated on a trace that isn't
   even a legal walk of the FSM.
2. Otherwise, every property in `spec.properties` is checked independently
   (see `properties.py` for exact per-property semantics) and the violation
   with the *smallest* `violation_index` is returned. Ties (two properties
   witnessed at the same index) are broken by the property's position in
   `spec.properties`, since `min()` keeps the first minimal element.

**Single index space (phase 1b hard invariant)**: every
`Verdict.violation_index` lives in the *step/event* space `[0, T-1]`, never
the state space `[0, T]` -- because phase 3 compares it against per-step
energies `e_t`, which are step-indexed, and mixing the two spaces would bake
in a silent off-by-one between ground truth and prediction. `Never`,
`RespondWithin` and `Reach` are witnessed by inspecting a *state*
(`states[i]`); that state index `i` is imputed to step `max(0, i - 1)` -- the
event that entered it, i.e. the transition one would blame and repair.
`NextImplies` is witnessed at state index `t + 1` for a trigger at step `t`;
the same `max(0, i - 1)` rule imputes that to `t`, matching the intuition that
a `NextImplies` violation is "caused" by the trigger itself. `_to_step_index`
implements this single conversion, applied uniformly after each per-property
check; `"transition"` violations are already step-indexed and untouched.

`find_all_violations` is a diagnostic helper (not used by `check`) that
returns every violation found, useful to inspect how many independent faults
a corrupted trace carries.
"""

from __future__ import annotations

from collections.abc import Sequence

from constrained_trace_ebm.fsm import (
    FSM,
    Spec,
    Trace,
    Verdict,
    derive_states,
    first_undefined_index,
)
from constrained_trace_ebm.monitors import assert_within_grammar
from constrained_trace_ebm.properties import Never, NextImplies, Reach, RespondWithin
from constrained_trace_ebm.validate import validate_fsm, validate_spec, validate_trace


def all_transitions_legal(fsm: FSM, trace: Trace) -> bool:
    """True iff every step of `trace` is a legal transition of `fsm`."""
    validate_fsm(fsm)
    validate_trace(fsm, trace)
    states = derive_states(fsm, trace.events)
    return first_undefined_index(states) is None


def _never_violation_index(prop: Never, fsm: FSM, states: Sequence[int]) -> int | None:
    for i, state in enumerate(states):
        if prop.props <= fsm.labels.get(state, frozenset()):
            return i
    return None


def _next_implies_violation_index(
    prop: NextImplies, fsm: FSM, states: Sequence[int], events: Sequence[str]
) -> int | None:
    for t, event in enumerate(events):
        if event == prop.trigger:
            next_state = states[t + 1]
            if prop.required not in fsm.labels.get(next_state, frozenset()):
                return t + 1
    return None


def _respond_within_violation_index(
    prop: RespondWithin, fsm: FSM, states: Sequence[int], events: Sequence[str]
) -> int | None:
    last_index = len(states) - 1
    pending_deadlines: list[int] = []
    for i, state in enumerate(states):
        label = fsm.labels.get(state, frozenset())
        if prop.response in label:
            pending_deadlines = []  # resolves every currently open obligation
        elif i in pending_deadlines:
            return i  # deadline reached, response never held in time
        if i < last_index and events[i] == prop.trigger:
            pending_deadlines.append(i + prop.k)
    return None


def _reach_violation_index(prop: Reach, fsm: FSM, states: Sequence[int]) -> int | None:
    last_index = len(states) - 1
    for i in range(min(prop.k, last_index) + 1):
        if prop.props <= fsm.labels.get(states[i], frozenset()):
            return None  # satisfied somewhere within the window -- no violation
    if prop.k <= last_index:
        return prop.k  # deadline index present and never satisfied -- violated
    return None  # trace ended before the deadline index -- pending, not violated


def _property_violation_state_index(
    prop, fsm: FSM, states: Sequence[int], events: Sequence[str]
) -> int | None:
    """The *state* index (0..T) at which `prop` is first witnessed as violated.
    Callers must convert this to a step index via `_to_step_index` before it
    reaches a `Verdict` -- see the module docstring."""
    if isinstance(prop, Never):
        return _never_violation_index(prop, fsm, states)
    if isinstance(prop, NextImplies):
        return _next_implies_violation_index(prop, fsm, states, events)
    if isinstance(prop, RespondWithin):
        return _respond_within_violation_index(prop, fsm, states, events)
    if isinstance(prop, Reach):
        return _reach_violation_index(prop, fsm, states)
    raise TypeError(f"unknown property type: {type(prop)!r}")


def _to_step_index(state_index: int) -> int:
    """Impute a violation witnessed at state index `state_index` to the
    step/event index that entered that state -- the single index space every
    `Verdict.violation_index` lives in. See the module docstring."""
    return max(0, state_index - 1)


def check(spec: Spec, trace: Trace) -> Verdict:
    """Exact ground-truth check. See module docstring for the ordering."""
    validate_spec(spec)
    assert_within_grammar(spec)
    validate_trace(spec.fsm, trace)
    states = derive_states(spec.fsm, trace.events)

    transition_violation = first_undefined_index(states)
    if transition_violation is not None:
        return Verdict(valid=False, violation_index=transition_violation, violated="transition")

    violations: list[tuple[int, str]] = []
    for prop in spec.properties:
        state_idx = _property_violation_state_index(prop, spec.fsm, states, trace.events)
        if state_idx is not None:
            violations.append((_to_step_index(state_idx), prop.id()))

    if not violations:
        return Verdict(valid=True, violation_index=None, violated=None)

    index, violated = min(violations, key=lambda pair: pair[0])
    return Verdict(valid=False, violation_index=index, violated=violated)


def violated_property_ids(spec: Spec, trace: Trace) -> list[str]:
    """Every property slot `trace` violates. The C2 eligibility test
    (PROTOCOL.md §4.4: localisation is scored on **single-violation instances**
    only) is `len(...) == 1`; "single violation" means one violated *slot*, not
    one violating occurrence."""
    return [v.violated for v in find_all_violations(spec, trace) if v.violated is not None]


def find_all_violations(spec: Spec, trace: Trace) -> list[Verdict]:
    """Diagnostic helper: every violation witnessed in the trace, sorted by index."""
    validate_spec(spec)
    assert_within_grammar(spec)
    validate_trace(spec.fsm, trace)
    states = derive_states(spec.fsm, trace.events)

    transition_violation = first_undefined_index(states)
    if transition_violation is not None:
        # Stop here, exactly as `check` does. Evaluating properties past the sink
        # invents faults: `labels.get(SINK, frozenset())` is empty, so a
        # `NextImplies` whose requirement is "not in" that empty set reports a
        # violation the trace never committed. A trace that is not a legal walk
        # of the FSM has no property semantics to report.
        return [Verdict(valid=False, violation_index=transition_violation, violated="transition")]

    results: list[Verdict] = []
    for prop in spec.properties:
        state_idx = _property_violation_state_index(prop, spec.fsm, states, trace.events)
        if state_idx is not None:
            results.append(Verdict(valid=False, violation_index=_to_step_index(state_idx), violated=prop.id()))
    return sorted(results, key=lambda v: v.violation_index)

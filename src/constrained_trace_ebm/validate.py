"""Central validator (PLAN.md "Trace semantics", PROTOCOL.md §1): every declared
bound is enforced at **every** L1/L2 entry point, not only at generation, and it
runs before any semantic check. `oracle.check` and `oracle.all_transitions_legal`
call into this module first; nothing downstream re-derives or re-checks what is
validated here.

`validate_trace`'s cache check is the load-bearing one: `Trace.states` is an
*optional derived cache*, never a factor in the semantic verdict -- `oracle`
always derives its own states via `fsm.derive_states`. A cache that disagrees
with that derivation is a **representation error** (raised here), never a
transition violation; a caller that never populates `states` gets exactly the
same verdict as one that populates it correctly.
"""

from __future__ import annotations

from constrained_trace_ebm.fsm import (
    ATOMIC_PROPS,
    EVENTS,
    FSM,
    K_MAX,
    MAX_STATES,
    P_MAX,
    P_MIN,
    SINK,
    T_MAX,
    Spec,
    Trace,
    derive_states,
)
from constrained_trace_ebm.properties import Never, NextImplies, Reach, RespondWithin


class ValidationError(ValueError):
    """A spec or trace violates a declared bound or well-formedness rule."""


class SpecTooLargeError(ValidationError):
    """Reserved for `monitors.py`: a spec's compiled product monitor exceeds
    `M_MAX`. Declared here (not there) so both `validate.py` and `monitors.py`
    raise from the same `ValidationError` hierarchy without a circular import."""


def validate_fsm(fsm: FSM) -> None:
    """Raise `ValidationError` if `fsm` violates a declared structural bound."""
    n = fsm.n_states
    if not (1 <= n <= MAX_STATES):
        raise ValidationError(f"fsm.n_states={n!r} out of range [1, {MAX_STATES}]")
    if fsm.initial not in range(n):
        raise ValidationError(f"fsm.initial={fsm.initial!r} not in range(0, {n})")

    for state, props in fsm.labels.items():
        if state not in range(n):
            raise ValidationError(f"labels key state={state!r} not in range(0, {n})")
        for prop in props:
            if prop not in ATOMIC_PROPS:
                raise ValidationError(f"label proposition {prop!r} not in ATOMIC_PROPS={ATOMIC_PROPS}")

    for (state, event), target in fsm.transitions.items():
        if state not in range(n):
            raise ValidationError(f"transition key state={state!r} not in range(0, {n})")
        if event not in EVENTS:
            raise ValidationError(f"transition event {event!r} not in EVENTS={EVENTS}")
        if target not in range(n):
            # Also catches an explicit SINK target: the sink is implicit in
            # partiality, never a value a transition table may name.
            raise ValidationError(f"transition target={target!r} not in range(0, {n})")


def validate_spec(spec: Spec) -> None:
    """Raise `ValidationError` if `spec` violates any declared bound (PROTOCOL.md
    §1) or well-formedness rule. Must be called before any semantic check."""
    validate_fsm(spec.fsm)

    # The bound counts *slots*, constraints plus goal, because that is what
    # `planning_spec()` conjoins and what the product monitor pays for. Counting
    # constraints alone would reject a goal-only spec, which is not trivially
    # satisfied, and admit a 3-constraint spec whose planning conjunction is 4.
    n_slots = len(spec.properties) + (1 if spec.goal is not None else 0)
    if not (P_MIN <= n_slots <= P_MAX):
        raise ValidationError(
            f"spec has {n_slots} property slots (constraints + goal), out of range [{P_MIN}, {P_MAX}]"
        )

    for prop in spec.properties:
        _validate_property(prop)

    if spec.goal is not None:
        if not isinstance(spec.goal, Reach):
            raise ValidationError(f"spec.goal must be a Reach property, got {type(spec.goal)!r}")
        _validate_property(spec.goal)


def _validate_property(prop) -> None:
    if isinstance(prop, Never):
        if not prop.props:
            raise ValidationError("Never.props is empty")
        for p in prop.props:
            if p not in ATOMIC_PROPS:
                raise ValidationError(f"Never proposition {p!r} not in ATOMIC_PROPS={ATOMIC_PROPS}")
    elif isinstance(prop, Reach):
        if not prop.props:
            raise ValidationError("Reach.props is empty")
        for p in prop.props:
            if p not in ATOMIC_PROPS:
                raise ValidationError(f"Reach proposition {p!r} not in ATOMIC_PROPS={ATOMIC_PROPS}")
        if prop.k not in range(1, K_MAX + 1):
            raise ValidationError(f"Reach.k={prop.k!r} out of range [1, {K_MAX}]")
    elif isinstance(prop, RespondWithin):
        if prop.trigger not in EVENTS:
            raise ValidationError(f"RespondWithin.trigger={prop.trigger!r} not in EVENTS={EVENTS}")
        if prop.response not in ATOMIC_PROPS:
            raise ValidationError(f"RespondWithin.response={prop.response!r} not in ATOMIC_PROPS={ATOMIC_PROPS}")
        if prop.k not in range(1, K_MAX + 1):
            raise ValidationError(f"RespondWithin.k={prop.k!r} out of range [1, {K_MAX}]")
    elif isinstance(prop, NextImplies):
        if prop.trigger not in EVENTS:
            raise ValidationError(f"NextImplies.trigger={prop.trigger!r} not in EVENTS={EVENTS}")
        if prop.required not in ATOMIC_PROPS:
            raise ValidationError(f"NextImplies.required={prop.required!r} not in ATOMIC_PROPS={ATOMIC_PROPS}")
    else:
        raise ValidationError(f"unknown property type: {type(prop)!r}")


def validate_trace(fsm: FSM, trace: Trace) -> None:
    """Raise `ValidationError` if `trace` violates a declared bound or, when a
    derived-state cache is present, disagrees with `derive_states(fsm, events)`.
    The cache is never a factor in the semantic verdict: a disagreement is a
    representation error, never a transition violation -- see module docstring."""
    events = trace.events
    if len(events) == 0:
        raise ValidationError("trace.events is empty: empty traces and zero-length prefixes are forbidden")
    if len(events) > T_MAX:
        raise ValidationError(f"len(trace.events)={len(events)} exceeds T_MAX={T_MAX}")
    for event in events:
        if event not in EVENTS:
            raise ValidationError(f"unknown event {event!r} not in EVENTS={EVENTS}")

    if trace.states is None:
        return

    states = trace.states
    if len(states) != len(events) + 1:
        raise ValidationError(f"len(trace.states)={len(states)} != len(trace.events)+1={len(events) + 1}")
    if states[0] != fsm.initial:
        raise ValidationError(f"trace.states[0]={states[0]!r} != fsm.initial={fsm.initial!r}")
    for state in states:
        if state != SINK and state not in range(fsm.n_states):
            raise ValidationError(f"state {state!r} neither SINK={SINK} nor in range(0, {fsm.n_states})")

    # This single equality subsumes "SINK only from the first undefined event
    # onward": derive_states already encodes that rule, so a cache that agrees
    # with it here has necessarily placed SINK correctly too. No separate check.
    derived = derive_states(fsm, events)
    if tuple(states) != derived:
        raise ValidationError(
            f"representation error: cached states {tuple(states)} disagree with derived states {derived}"
        )

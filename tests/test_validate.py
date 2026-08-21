"""Tests for the central validator (PLAN.md "Trace semantics", PROTOCOL.md §1):
one focused case per rejection rule in `validate_spec`/`validate_trace`, plus
the negative-state and sampled-spec sanity checks."""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path

import pytest

from constrained_trace_ebm.fsm import (
    FSM,
    K_MAX,
    MAX_STATES,
    P_MAX,
    P_MIN,
    SINK,
    T_MAX,
    Spec,
    Trace,
    sample_spec,
)
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, NextImplies, Reach, RespondWithin
from constrained_trace_ebm.validate import (
    ValidationError,
    validate_spec,
    validate_trace,
)

_FSM = FSM(
    n_states=2,
    transitions={(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1},
    initial=0,
    labels={0: frozenset({"idle"}), 1: frozenset({"busy"})},
)
_SPEC = Spec(fsm=_FSM, properties=(Never(frozenset({"error"})),))


def test_baseline_fsm_and_spec_are_valid() -> None:
    validate_spec(_SPEC)  # must not raise


def _with_fsm(**changes) -> Spec:
    return Spec(fsm=dataclasses.replace(_FSM, **changes), properties=_SPEC.properties)


def _with_properties(*properties) -> Spec:
    return Spec(fsm=_FSM, properties=properties)


# ---------------------------------------------------------------------------
# validate_spec: FSM well-formedness.
# ---------------------------------------------------------------------------

_INVALID_SPECS = {
    "n_states_too_small": _with_fsm(n_states=0),
    "n_states_too_large": _with_fsm(n_states=MAX_STATES + 1),
    "initial_out_of_range": _with_fsm(initial=5),
    "label_state_out_of_range": _with_fsm(labels={5: frozenset({"idle"})}),
    "label_prop_unknown": _with_fsm(labels={0: frozenset({"nope"})}),
    "transition_state_out_of_range": _with_fsm(transitions={(5, "tick"): 0}),
    "transition_event_unknown": _with_fsm(transitions={(0, "bogus"): 0}),
    "transition_target_out_of_range": _with_fsm(transitions={(0, "tick"): 5}),
    "transition_target_is_sink": _with_fsm(transitions={(0, "tick"): SINK}),
    "too_many_properties": _with_properties(*([Never(frozenset({"error"}))] * (P_MAX + 1))),
    "fewer_than_p_min_properties": _with_properties(*([Never(frozenset({"error"}))] * (P_MIN - 1))),
    "never_empty_props": _with_properties(Never(frozenset())),
    "never_unknown_prop": _with_properties(Never(frozenset({"nope"}))),
    "reach_empty_props": _with_properties(Reach(frozenset(), k=1)),
    "reach_unknown_prop": _with_properties(Reach(frozenset({"nope"}), k=1)),
    "reach_k_too_small": _with_properties(Reach(frozenset({"idle"}), k=0)),
    "reach_k_too_large": _with_properties(Reach(frozenset({"idle"}), k=K_MAX + 1)),
    "respond_within_trigger_unknown": _with_properties(RespondWithin("bogus", "idle", k=1)),
    "respond_within_response_unknown": _with_properties(RespondWithin("tick", "nope", k=1)),
    "respond_within_k_too_small": _with_properties(RespondWithin("tick", "idle", k=0)),
    "respond_within_k_too_large": _with_properties(RespondWithin("tick", "idle", k=K_MAX + 1)),
    "next_implies_trigger_unknown": _with_properties(NextImplies("bogus", "idle")),
    "next_implies_required_unknown": _with_properties(NextImplies("tick", "nope")),
}


@pytest.mark.parametrize("spec", _INVALID_SPECS.values(), ids=list(_INVALID_SPECS.keys()))
def test_validate_spec_rejects(spec: Spec) -> None:
    with pytest.raises(ValidationError):
        validate_spec(spec)


def test_validate_spec_rejects_unknown_property_type() -> None:
    class _NotAProperty:
        pass

    with pytest.raises(ValidationError):
        validate_spec(_with_properties(_NotAProperty()))


def test_goal_counts_as_a_property_slot_and_must_be_reach() -> None:
    goal = Reach(frozenset({"idle"}), k=1)
    validate_spec(Spec(fsm=_FSM, properties=(), goal=goal))
    with pytest.raises(ValidationError):
        validate_spec(Spec(fsm=_FSM, properties=_SPEC.properties * P_MAX, goal=goal))
    with pytest.raises(ValidationError):
        validate_spec(Spec(fsm=_FSM, properties=_SPEC.properties, goal=Never(frozenset({"error"}))))


def test_l1_entrypoint_rejects_invalid_spec_before_semantics() -> None:
    invalid = _with_properties(Never(frozenset()))
    with pytest.raises(ValidationError):
        check(invalid, Trace(events=("tick",)))


# ---------------------------------------------------------------------------
# validate_trace.
# ---------------------------------------------------------------------------


def test_validate_trace_accepts_a_well_formed_trace() -> None:
    validate_trace(_FSM, Trace(events=("tick", "req0")))  # must not raise


def test_validate_trace_rejects_empty_events() -> None:
    with pytest.raises(ValidationError):
        validate_trace(_FSM, Trace(events=()))


def test_validate_trace_rejects_events_longer_than_t_max() -> None:
    with pytest.raises(ValidationError):
        validate_trace(_FSM, Trace(events=("tick",) * (T_MAX + 1)))


def test_validate_trace_rejects_unknown_event() -> None:
    with pytest.raises(ValidationError):
        validate_trace(_FSM, Trace(events=("bogus",)))


def test_validate_trace_rejects_cached_states_wrong_length() -> None:
    with pytest.raises(ValidationError):
        validate_trace(_FSM, Trace(events=("tick",), states=(0, 0, 0)))


def test_validate_trace_rejects_cached_states_wrong_initial() -> None:
    with pytest.raises(ValidationError):
        validate_trace(_FSM, Trace(events=("tick",), states=(1, 1)))


def test_validate_trace_rejects_cached_state_out_of_range() -> None:
    with pytest.raises(ValidationError):
        validate_trace(_FSM, Trace(events=("tick",), states=(0, 99)))


def test_validate_trace_rejects_disagreeing_cache_as_representation_error() -> None:
    # "tick" legally self-loops at state 0 -- the correct cache is (0, 0), not (0, 1).
    with pytest.raises(ValidationError, match="representation error"):
        validate_trace(_FSM, Trace(events=("tick",), states=(0, 1)))


def test_validate_trace_allows_sink_only_via_derive_states_agreement() -> None:
    # "req1" is undefined from state 0 in _FSM: the only cache that agrees with
    # derive_states is (0, SINK).
    validate_trace(_FSM, Trace(events=("req1",), states=(0, SINK)))  # must not raise


# ---------------------------------------------------------------------------
# SINK is never a tensor index; sample_spec always produces a valid spec.
# ---------------------------------------------------------------------------


def test_sink_is_negative_and_never_used_as_a_bare_index() -> None:
    """`SINK == -1` must never be used to index `labels`/`transitions` directly
    -- a bare `d[state]` would silently alias the last real-state slot (e.g.
    `some_list[-1]`), whereas `d.get(state, default)` returns the default for
    any key, including `SINK`, that isn't in the dict. This is a grep-style
    check over `oracle.py`'s source, not a full data-flow proof: it does not
    cover other modules (e.g. a future tensor encoder), and it would not catch
    a `.get(state)` call that dropped the default. It is honest about that
    limited scope, but it does catch the specific bug class this module is
    prone to: a raw `fsm.labels[state]` or `fsm.transitions[(state, event)]`
    where `state` may be `SINK`."""
    assert SINK == -1

    oracle_src = (Path(__file__).parent.parent / "src" / "constrained_trace_ebm" / "oracle.py").read_text()
    assert "labels[" not in oracle_src
    assert "transitions[" not in oracle_src


def test_sample_spec_always_passes_validate_spec() -> None:
    rng = random.Random(0)
    for _ in range(200):
        validate_spec(sample_spec(rng))  # must not raise

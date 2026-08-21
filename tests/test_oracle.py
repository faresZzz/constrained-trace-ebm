"""Gold tests for the oracle: hand-written tiny FSMs/traces with exact expected
`Verdict`s. This is the ground truth for the whole project, so it gets the
strongest tests -- at least two cases per property class, plus transition
legality, plus the "trace ends before the deadline" edge case.
"""

from __future__ import annotations

import pytest

from constrained_trace_ebm import monitors
from constrained_trace_ebm.fsm import (
    FSM,
    MAX_STATES,
    SINK,
    Spec,
    Trace,
    Verdict,
    derive_states,
)
from constrained_trace_ebm.oracle import (
    all_transitions_legal,
    check,
    find_all_violations,
)
from constrained_trace_ebm.properties import Never, NextImplies, Reach, RespondWithin
from constrained_trace_ebm.validate import SpecTooLargeError, ValidationError

# A tiny 2-state FSM: 0=idle, 1=error (labelled "error"). "req0" moves 0->1,
# "tick" self-loops on either state.
_SMALL_FSM = FSM(
    n_states=2,
    transitions={(0, "tick"): 0, (0, "reset"): 0, (0, "req0"): 1, (1, "tick"): 1},
    initial=0,
    labels={0: frozenset({"idle"}), 1: frozenset({"error"})},
)


# ---------------------------------------------------------------------------
# Transition legality.
# ---------------------------------------------------------------------------


def test_undefined_event_is_a_transition_violation_at_its_index() -> None:
    # rel0 is undefined from state 0; the derived cache confirms the sink.
    trace = Trace(events=("rel0",), states=(0, SINK))
    spec = Spec(fsm=_SMALL_FSM, properties=(Never(frozenset({"error"})),))
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violation_index == 0
    assert verdict.violated == "transition"


def test_mismatched_cached_states_are_a_representation_error() -> None:
    """Under event-only semantics (PLAN.md "Trace semantics", PROTOCOL.md §1)
    there is no independently-authoritative state sequence to disagree with the
    transition table -- a cache that disagrees with `derive_states` is a
    representation error, not a transition violation. Replaces the old
    `test_mismatched_next_state_is_a_transition_violation`."""
    # "tick" from state 0 legally goes to 0, not 1: states[1] disagrees with derive_states.
    trace = Trace(events=("tick",), states=(0, 1))
    spec = Spec(fsm=_SMALL_FSM, properties=(Never(frozenset({"error"})),))
    with pytest.raises(ValidationError):
        check(spec, trace)


def test_legal_trace_has_no_transition_violation() -> None:
    # Vacuous filler property: "reset" never fires in this trace.
    spec = Spec(fsm=_SMALL_FSM, properties=(NextImplies("reset", "idle"),))
    trace = Trace(states=(0, 0, 1), events=("tick", "req0"))
    assert all_transitions_legal(_SMALL_FSM, trace)
    assert check(spec, trace).valid


def test_undefined_event_mid_trace_sinks_for_the_rest_of_the_trace() -> None:
    """rel0 is undefined from state 1 (only "tick" is defined there); the run
    sinks and stays there for the rest of the trace -- no re-simulated suffix
    (PLAN.md "Trace semantics")."""
    spec = Spec(fsm=_SMALL_FSM, properties=(Never(frozenset({"error"})),))
    trace = Trace(events=("req0", "rel0", "tick"))
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violated == "transition"
    assert verdict.violation_index == 1
    assert derive_states(_SMALL_FSM, trace.events) == (0, 1, SINK, SINK)


def test_all_transitions_legal_rejects_an_out_of_bounds_fsm() -> None:
    invalid = FSM(
        n_states=MAX_STATES + 1,
        transitions={(0, "tick"): 0},
        initial=0,
        labels={0: frozenset({"idle"})},
    )
    with pytest.raises(ValidationError):
        all_transitions_legal(invalid, Trace(events=("tick",)))


# ---------------------------------------------------------------------------
# Never.
# ---------------------------------------------------------------------------


def test_never_violation_at_the_first_forbidden_state() -> None:
    # "error" is witnessed at state index 2; imputed to step 1 (the transition that
    # entered it) -- the single index-space invariant (phase 1b).
    spec = Spec(fsm=_SMALL_FSM, properties=(Never(frozenset({"error"})),))
    trace = Trace(states=(0, 0, 1), events=("tick", "req0"))
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violation_index == 1
    assert verdict.violated == "never:error"


def test_never_violation_at_the_initial_state_clamps_to_step_zero() -> None:
    """Edge case for `max(0, i - 1)`: a forbidden initial state (i=0) has no
    entering transition, so it is imputed to step 0, not -1."""
    bad_initial_fsm = FSM(
        n_states=2,
        transitions={(0, "tick"): 0, (1, "tick"): 1},
        initial=0,
        labels={0: frozenset({"error"}), 1: frozenset({"idle"})},
    )
    spec = Spec(fsm=bad_initial_fsm, properties=(Never(frozenset({"error"})),))
    trace = Trace(states=(0, 0), events=("tick",))
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violation_index == 0
    assert verdict.violated == "never:error"


def test_never_satisfied_when_forbidden_state_is_avoided() -> None:
    spec = Spec(fsm=_SMALL_FSM, properties=(Never(frozenset({"error"})),))
    trace = Trace(states=(0, 0, 0), events=("tick", "reset"))
    verdict = check(spec, trace)
    assert verdict.valid is True
    assert verdict.violation_index is None
    assert verdict.violated is None


# ---------------------------------------------------------------------------
# NextImplies.
# ---------------------------------------------------------------------------


def test_next_implies_violation_imputed_to_the_trigger_step() -> None:
    # "req0" must be immediately followed by "idle" holding -- but it lands on "error".
    # Witnessed at state index 1 (the state after the trigger); imputed to step 0
    # (the trigger step itself), per the single index-space invariant.
    spec = Spec(fsm=_SMALL_FSM, properties=(NextImplies("req0", "idle"),))
    trace = Trace(states=(0, 1), events=("req0",))
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violation_index == 0
    assert verdict.violated == "next:req0->idle"


def test_next_implies_satisfied_when_required_prop_holds() -> None:
    spec = Spec(fsm=_SMALL_FSM, properties=(NextImplies("req0", "error"),))
    trace = Trace(states=(0, 1), events=("req0",))
    assert check(spec, trace).valid is True


# ---------------------------------------------------------------------------
# RespondWithin.
# ---------------------------------------------------------------------------


_RESPOND_FSM = FSM(
    n_states=3,
    transitions={(0, "req0"): 1, (1, "tick"): 1, (1, "rel0"): 2, (2, "tick"): 2},
    initial=0,
    labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"grant0"})},
)


def test_respond_within_satisfied_when_response_arrives_in_time() -> None:
    spec = Spec(fsm=_RESPOND_FSM, properties=(RespondWithin("req0", "grant0", k=2),))
    trace = Trace(states=(0, 1, 2), events=("req0", "rel0"))
    verdict = check(spec, trace)
    assert verdict.valid is True


def test_respond_within_violation_when_deadline_expires_unmet() -> None:
    # Deadline is witnessed at state index t + k = 0 + 2 = 2; imputed to step 1
    # (the transition that entered the deadline state), per the single index-space
    # invariant -- the trigger step t=0 is available separately as corrupted_index
    # in the generator (traces.py), which is often different from this index.
    spec = Spec(fsm=_RESPOND_FSM, properties=(RespondWithin("req0", "grant0", k=2),))
    trace = Trace(states=(0, 1, 1, 1), events=("req0", "tick", "tick"))
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violation_index == 1
    assert verdict.violated == "respond:req0->grant0@k=2"


def test_respond_within_truncated_trace_before_deadline_is_not_a_violation() -> None:
    """A trace shorter than the deadline may just be a prefix of a longer legal
    execution -- the documented decision is that this does NOT count as a
    violation."""
    spec = Spec(fsm=_RESPOND_FSM, properties=(RespondWithin("req0", "grant0", k=2),))
    trace = Trace(states=(0, 1), events=("req0",))  # ends at index 1, deadline is 2
    verdict = check(spec, trace)
    assert verdict.valid is True
    assert verdict.violation_index is None


def test_respond_within_overlapping_triggers_keep_the_oldest_deadline() -> None:
    fsm = FSM(
        n_states=2,
        transitions={(0, "req0"): 1, (1, "req0"): 1, (1, "tick"): 1},
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"})},
    )
    spec = Spec(fsm=fsm, properties=(RespondWithin("req0", "grant0", k=3),))
    trace = Trace(events=("req0", "req0", "tick", "tick"))
    verdict = check(spec, trace)
    assert verdict == Verdict(False, 2, "respond:req0->grant0@k=3")


def test_identical_events_give_identical_verdicts_regardless_of_cached_states() -> None:
    """The cache is never a factor in the semantic verdict (PLAN.md "Trace
    semantics"): a trace with no cache and one with a correct cache must agree
    exactly."""
    spec = Spec(fsm=_RESPOND_FSM, properties=(RespondWithin("req0", "grant0", k=2),))
    events = ("req0", "rel0")
    trace_no_cache = Trace(events=events)
    trace_with_cache = Trace(events=events, states=derive_states(_RESPOND_FSM, events))
    assert check(spec, trace_no_cache) == check(spec, trace_with_cache)


def test_find_all_violations_enforces_the_compiled_monitor_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = Spec(fsm=_RESPOND_FSM, properties=(RespondWithin("req0", "grant0", k=2),))
    monitors._CACHE.clear()
    monkeypatch.setattr(monitors, "M_MAX", 2)
    with pytest.raises(SpecTooLargeError, match="M_MAX=2"):
        find_all_violations(spec, Trace(events=("req0", "tick")))


# ---------------------------------------------------------------------------
# Reach.
# ---------------------------------------------------------------------------

# A 4-state chain 0->1->2->3 via "tick", each state uniquely labelled, self-loop
# at the end -- lets one test each of Reach's four outcomes with a fresh k/prop.
_REACH_FSM = FSM(
    n_states=4,
    transitions={(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 3, (3, "tick"): 3},
    initial=0,
    labels={
        0: frozenset({"idle"}),
        1: frozenset({"busy"}),
        2: frozenset({"full"}),
        3: frozenset({"error"}),
    },
)


def test_reach_satisfied_at_the_initial_state() -> None:
    spec = Spec(fsm=_REACH_FSM, properties=(Reach(frozenset({"idle"}), k=3),))
    trace = Trace(events=("tick", "tick", "tick"))
    assert check(spec, trace).valid is True


def test_reach_satisfied_exactly_at_the_deadline_index() -> None:
    spec = Spec(fsm=_REACH_FSM, properties=(Reach(frozenset({"full"}), k=2),))
    trace = Trace(events=("tick", "tick"))
    assert check(spec, trace).valid is True


def test_reach_violation_when_deadline_expires_unmet() -> None:
    # "error" is never reached within the k=2 window (only up to state 2); the
    # deadline state index k=2 is imputed to step 1.
    spec = Spec(fsm=_REACH_FSM, properties=(Reach(frozenset({"error"}), k=2),))
    trace = Trace(events=("tick", "tick"))
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violation_index == 1
    assert verdict.violated == "reach:error@k=2"


def test_reach_pending_when_trace_ends_before_the_deadline() -> None:
    """Same truncation rule as `RespondWithin`: ending before the deadline index
    is pending, not violated."""
    spec = Spec(fsm=_REACH_FSM, properties=(Reach(frozenset({"error"}), k=3),))
    trace = Trace(events=("tick",))
    verdict = check(spec, trace)
    assert verdict.valid is True
    assert verdict.violation_index is None


# ---------------------------------------------------------------------------
# check() ordering: transition legality first, then earliest property.
# ---------------------------------------------------------------------------


def test_transition_violation_takes_priority_over_property_violation() -> None:
    spec = Spec(fsm=_SMALL_FSM, properties=(Never(frozenset({"error"})),))
    # rel0 is undefined from state 0 -- transition wins even though a Never
    # A genuine competition, not a walkover: `req0` really does enter the
    # forbidden "error" state, so the Never violation is witnessed at step 0 --
    # strictly *earlier* than the undefined `rel0` at step 1. Transition legality
    # still wins, because a trace that is not even a legal walk of the FSM is not
    # one whose properties are worth evaluating.
    assert check(spec, Trace(events=("req0",))).violated == "never:error"  # the loser, on its own
    trace = Trace(events=("req0", "rel0"), states=(0, 1, SINK))
    verdict = check(spec, trace)
    assert verdict.violated == "transition"
    assert verdict.violation_index == 1


def test_find_all_violations_reports_every_violation_sorted_by_index() -> None:
    # Both violations are witnessed at state index 1, so both are imputed to step 0.
    spec = Spec(
        fsm=_SMALL_FSM,
        properties=(Never(frozenset({"error"})), NextImplies("req0", "idle")),
    )
    trace = Trace(states=(0, 1), events=("req0",))
    violations = find_all_violations(spec, trace)
    ids = [(v.violation_index, v.violated) for v in violations]
    assert ids == [(0, "never:error"), (0, "next:req0->idle")]

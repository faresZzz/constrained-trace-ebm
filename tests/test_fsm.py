"""Structural sanity and the permissive/restrictive invariant for the three
FSM families: the raw FSM must legally reach a state that violates each of
its own declared properties -- otherwise T2/T3 negatives would be
unconstructible (OBJECTIFS.md §6). Since phase 1b, every family carries both
a `Never` and a `RespondWithin`, so both must be independently reachable."""

from __future__ import annotations

import random

import pytest

from constrained_trace_ebm.fsm import (
    MAX_STATES,
    SINK,
    Trace,
    arbiter,
    bounded_counter,
    derive_states,
    first_undefined_index,
    handshake,
    sample_spec,
)
from constrained_trace_ebm.oracle import all_transitions_legal, check


def _assert_valid_fsm_shape(spec) -> None:
    fsm = spec.fsm
    assert 0 <= fsm.initial < fsm.n_states
    for (state, _event), target in fsm.transitions.items():
        assert 0 <= state < fsm.n_states
        assert 0 <= target < fsm.n_states
    for state in fsm.labels:
        assert 0 <= state < fsm.n_states


# ---------------------------------------------------------------------------
# arbiter: Never({"grant0","grant1"}) (mutex) + RespondWithin("req0","grant0",k) (fairness)
# ---------------------------------------------------------------------------


def test_arbiter_default_shape() -> None:
    _assert_valid_fsm_shape(arbiter())


def test_arbiter_permissive_reaches_forbidden_both_grant_state() -> None:
    spec = arbiter(n_clients=2)
    trace = Trace(states=(0, 1, 3), events=("req0", "req1"))
    assert all_transitions_legal(spec.fsm, trace)  # legal walk of the FSM
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violated == "never:grant0+grant1"


def test_arbiter_permissive_path_starves_req0() -> None:
    """Client 1 holds the grant, client 0 requests and is left pending
    forever (legally looping on `tick`) -- fairness violation, no forbidden
    state visited."""
    spec = arbiter(n_clients=2, k=4)
    trace = Trace(states=(0, 2, 4, 4, 4, 4, 4), events=("req1", "req0", "tick", "tick", "tick", "tick"))
    assert all_transitions_legal(spec.fsm, trace)
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violated == "respond:req0->grant0@k=4"


def test_arbiter_has_a_positive_trace() -> None:
    spec = arbiter(n_clients=2)
    trace = Trace(states=(0, 1, 0), events=("req0", "rel0"))
    assert check(spec, trace).valid


def test_arbiter_single_client_makes_both_properties_vacuous() -> None:
    """n_clients=1 is a lighter variant used only for `sample_spec` dataset
    variety: both the mutex overlap state and the fairness-pending state
    become unreachable, so it must never be used to generate T2/T3
    negatives -- `traces.build_dataset`'s pool excludes it entirely."""
    spec = arbiter(n_clients=1)
    assert (0, "req1") not in spec.fsm.transitions
    assert (1, "req1") not in spec.fsm.transitions
    assert (2, "req0") not in spec.fsm.transitions


# ---------------------------------------------------------------------------
# handshake: RespondWithin("req0","grant0",k) + Never({"error"})
# ---------------------------------------------------------------------------


def test_handshake_default_shape() -> None:
    _assert_valid_fsm_shape(handshake())


def test_handshake_permissive_path_never_responds() -> None:
    spec = handshake(k=4)
    trace = Trace(states=(0, 1, 1, 1, 1, 1), events=("req0", "tick", "tick", "tick", "tick"))
    assert all_transitions_legal(spec.fsm, trace)
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violated == "respond:req0->grant0@k=4"
    assert verdict.violation_index == 3  # deadline state index 4, imputed to step 4-1


def test_handshake_permissive_double_request_reaches_error() -> None:
    spec = handshake(k=4)
    trace = Trace(states=(0, 1, 3), events=("req0", "req0"))
    assert all_transitions_legal(spec.fsm, trace)
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violated == "never:error"
    assert verdict.violation_index == 1  # error at state index 2, imputed to step 2-1


def test_handshake_has_a_positive_trace_that_genuinely_satisfies_the_deadline() -> None:
    spec = handshake(k=4)
    # grant0 appears at state index 2, well inside the k=4 window (deadline state index 4).
    trace = Trace(states=(0, 1, 2, 0, 0), events=("req0", "rel0", "tick", "tick"))
    assert check(spec, trace).valid


# ---------------------------------------------------------------------------
# bounded_counter: Never({"error"}) + RespondWithin("reset","idle",k) (draining)
# ---------------------------------------------------------------------------


def test_bounded_counter_default_shape() -> None:
    _assert_valid_fsm_shape(bounded_counter())


def test_bounded_counter_permissive_overflow_into_error() -> None:
    spec = bounded_counter(n=5)
    trace = Trace(states=(0, 1, 2, 3, 4, 5), events=("tick", "tick", "tick", "tick", "tick"))
    assert all_transitions_legal(spec.fsm, trace)
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violated == "never:error"
    assert verdict.violation_index == 4  # error at state index 5, imputed to step 5-1


def test_bounded_counter_permissive_path_starves_the_drain() -> None:
    """`reset` starts draining; repeatedly hitting `reset` again (legal) instead
    of `tick` restarts the drain and never reaches idle -- fairness-style
    violation, no forbidden state visited."""
    spec = bounded_counter(n=5, k=4)
    trace = Trace(states=(0, 1, 2, 6, 6, 6, 6, 6), events=("tick", "tick", "reset", "reset", "reset", "reset", "reset"))
    assert all_transitions_legal(spec.fsm, trace)
    verdict = check(spec, trace)
    assert verdict.valid is False
    assert verdict.violated == "respond:reset->idle@k=4"


def test_bounded_counter_has_a_positive_trace() -> None:
    spec = bounded_counter(n=5)
    # reset -> draining(6) -> tick completes the drain back to idle, well within k=4.
    trace = Trace(states=(0, 1, 2, 6, 0), events=("tick", "tick", "reset", "tick"))
    assert check(spec, trace).valid


def test_bounded_counter_rejects_too_many_states() -> None:
    with pytest.raises(ValueError):
        bounded_counter(n=MAX_STATES)  # n + 2 > MAX_STATES


def test_bounded_counter_max_n_is_eight_with_the_draining_state() -> None:
    """n + 2 (counting states + error + draining) must fit MAX_STATES=10."""
    bounded_counter(n=8)  # 8 + 2 == 10, allowed
    with pytest.raises(ValueError):
        bounded_counter(n=9)  # 9 + 2 == 11, no longer allowed


def test_derive_states_enters_sink_at_the_first_undefined_event_and_stays_there() -> None:
    fsm = handshake().fsm
    states = derive_states(fsm, ("req0", "rel1", "tick"))
    assert states == (0, 1, SINK, SINK)
    assert first_undefined_index(states) == 1


def test_first_undefined_index_is_none_for_a_legal_walk() -> None:
    assert first_undefined_index(derive_states(handshake().fsm, ("req0", "rel0", "tick"))) is None


# ---------------------------------------------------------------------------
# sample_spec
# ---------------------------------------------------------------------------


def test_sample_spec_always_fits_max_states() -> None:
    rng = random.Random(0)
    for _ in range(50):
        spec = sample_spec(rng)
        assert spec.fsm.n_states <= MAX_STATES


def test_sample_spec_is_deterministic_given_the_same_rng_state() -> None:
    rng1 = random.Random(7)
    rng2 = random.Random(7)
    specs1 = [sample_spec(rng1) for _ in range(10)]
    specs2 = [sample_spec(rng2) for _ in range(10)]
    assert specs1 == specs2

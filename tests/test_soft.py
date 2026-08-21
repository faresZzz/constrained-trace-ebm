"""Rock 1's proof that L2 is exact (PLAN.md, Rock 1 "Proof").

The load-bearing test here is `test_interior_distribution_matches_brute_force`.
A hard-trace-only comparison against L1 is **not** sufficient: a one-hot input
collapses the correlation between the FSM state and the monitor state into a
binary verdict, so a soft calculation that propagates the two marginals
separately -- which is wrong -- would still pass it. Only agreement with a
brute-force weighted enumeration over *all* event sequences, at interior
distributions, on multi-property specs, pins the joint law down.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from constrained_trace_ebm.fsm import (
    EVENTS,
    FSM,
    T_MAX,
    Spec,
    Trace,
    arbiter,
    bounded_counter,
    handshake,
)
from constrained_trace_ebm.monitors import compile_monitor
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, NextImplies, Reach, RespondWithin
from constrained_trace_ebm.soft import hard_logits, log_satisfaction
from constrained_trace_ebm.validate import ValidationError

NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# Tiny models, one per property class plus two multi-property ones. They are
# deliberately partial: most events are undefined from most states, so a
# meaningful share of the mass goes to the rejecting sink and the sink
# accounting is exercised by every test below rather than only by its own.
# ---------------------------------------------------------------------------


def _spec(n_states, transitions, labels, properties, initial=0) -> Spec:
    return Spec(
        fsm=FSM(n_states=n_states, transitions=transitions, initial=initial, labels=labels),
        properties=properties,
    )


def never_spec() -> Spec:
    """0=idle -> 1=error on `req0`; `Never({error})` forbids ever arriving."""
    return _spec(
        2,
        {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1, (1, "reset"): 0},
        {0: frozenset({"idle"}), 1: frozenset({"error"})},
        (Never(frozenset({"error"})),),
    )


def respond_spec(k: int = 2) -> Spec:
    """0=idle, 1=waiting, 2=granted. `tick` legally stalls in `waiting` forever;
    `RespondWithin(req0 -> grant0, k)` is what forbids stalling past `k`.
    `req0` self-loops in `waiting` so obligations can genuinely overlap."""
    return _spec(
        3,
        {
            (0, "tick"): 0,
            (0, "req0"): 1,
            (1, "tick"): 1,
            (1, "req0"): 1,
            (1, "rel0"): 2,
            (2, "tick"): 0,
        },
        {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"grant0"})},
        (RespondWithin("req0", "grant0", k),),
    )


def next_implies_spec() -> Spec:
    """`req0` must land somewhere `busy`; from state 2 it legally lands in idle."""
    return _spec(
        3,
        {
            (0, "req0"): 1,
            (0, "tick"): 2,
            (1, "tick"): 0,
            (2, "req0"): 0,
            (2, "tick"): 2,
        },
        {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"idle"})},
        (NextImplies("req0", "busy"),),
    )


def reach_spec(k: int = 2) -> Spec:
    """The goal class: reach a `full` state within `k` steps. `tick` stalls."""
    return _spec(
        3,
        {
            (0, "tick"): 0,
            (0, "req0"): 1,
            (1, "tick"): 1,
            (1, "rel0"): 2,
            (2, "tick"): 2,
        },
        {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"full"})},
        (Reach(frozenset({"full"}), k),),
    )


def goal_under_constraint_spec() -> Spec:
    """A goal *and* a safety constraint over one FSM -- the shape C6 needs.

    Reaching `full` requires passing through 1, and `req1` from 1 legally enters
    the forbidden `error` state, so the two properties genuinely interact.
    """
    return _spec(
        4,
        {
            (0, "tick"): 0,
            (0, "req0"): 1,
            (1, "rel0"): 2,
            (1, "req1"): 3,
            (1, "tick"): 1,
            (2, "tick"): 2,
            (3, "tick"): 3,
        },
        {
            0: frozenset({"idle"}),
            1: frozenset({"busy"}),
            2: frozenset({"full"}),
            3: frozenset({"error"}),
        },
        (Never(frozenset({"error"})), Reach(frozenset({"full"}), 3)),
    )


def multi_property_spec() -> Spec:
    """`Never` and `RespondWithin` over one FSM, sharing every event choice.

    This is the spec that separates a joint propagation from a per-property one:
    the two properties are satisfied or breached by the *same* draws, so the
    probability of their conjunction is not the product of their probabilities.
    """
    return _spec(
        4,
        {
            (0, "tick"): 0,
            (0, "req0"): 1,
            (1, "tick"): 1,
            (1, "rel0"): 2,
            (1, "req1"): 3,
            (2, "tick"): 0,
            (2, "req0"): 1,
            (3, "tick"): 3,
        },
        {
            0: frozenset({"idle"}),
            1: frozenset({"busy"}),
            2: frozenset({"grant0"}),
            3: frozenset({"error"}),
        },
        (Never(frozenset({"error"})), RespondWithin("req0", "grant0", 2)),
    )


ALL_SPECS = {
    "never": never_spec(),
    "respond": respond_spec(),
    "next_implies": next_implies_spec(),
    "reach": reach_spec(),
    "goal_under_constraint": goal_under_constraint_spec(),
    "multi_property": multi_property_spec(),
}

# Six events make exhaustive vertex checks scale as 6**T. T=3 (216 traces per
# spec) is the largest committed CI sweep; interior enumeration uses T=4
# (1,296 weighted traces), while the one-off T=5 proof remains outside CI.
EXHAUSTIVE_HORIZONS = (1, 2, 3)


# ---------------------------------------------------------------------------
# Brute-force reference: enumerate every event sequence, weight it by q, and sum
# the ones L1 calls valid. This is the definition L2 has to reproduce.
# ---------------------------------------------------------------------------


def brute_force_log_prob(spec: Spec, logits: torch.Tensor) -> torch.Tensor:
    log_q = torch.log_softmax(logits, dim=-1)
    horizon = logits.shape[0]
    terms = [
        sum(log_q[t, EVENTS.index(event)] for t, event in enumerate(events))
        for events in itertools.product(EVENTS, repeat=horizon)
        if check(spec, Trace(events=events)).valid
    ]
    if not terms:
        return torch.tensor(NEG_INF, dtype=logits.dtype)
    return torch.logsumexp(torch.stack(terms), dim=0)


def interior_logits(horizon: int, seed: int) -> torch.Tensor:
    """Strictly interior logits: every event keeps positive probability, which is
    what makes the correlation between FSM state and monitor state visible."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(horizon, len(EVENTS), generator=generator, dtype=torch.float64)


# ---------------------------------------------------------------------------
# (i) Exhaustive agreement with L1 on hard traces.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ALL_SPECS))
@pytest.mark.parametrize("horizon", EXHAUSTIVE_HORIZONS)
def test_hard_traces_agree_with_l1_exhaustively(name: str, horizon: int) -> None:
    spec = ALL_SPECS[name]
    monitor = compile_monitor(spec)
    for events in itertools.product(EVENTS, repeat=horizon):
        log_p = log_satisfaction(spec, hard_logits(events), monitor)
        valid = check(spec, Trace(events=events)).valid
        if valid:
            assert log_p.item() == pytest.approx(0.0, abs=1e-12), events
        else:
            assert log_p.item() == NEG_INF, events


def test_hard_logits_rejects_an_unknown_event() -> None:
    with pytest.raises(ValidationError):
        hard_logits(("bogus",))


# ---------------------------------------------------------------------------
# (ii) The load-bearing one: interior distributions against brute force.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ALL_SPECS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_interior_distribution_matches_brute_force(name: str, seed: int) -> None:
    spec = ALL_SPECS[name]
    horizon = 4
    logits = interior_logits(horizon, seed)
    assert log_satisfaction(spec, logits).item() == pytest.approx(
        brute_force_log_prob(spec, logits).item(), abs=1e-10
    )


@pytest.mark.parametrize("logits", [torch.zeros(4), torch.zeros(1, len(EVENTS) - 1)])
def test_log_satisfaction_rejects_bad_logit_shape(logits: torch.Tensor) -> None:
    with pytest.raises(ValidationError):
        log_satisfaction(never_spec(), logits)


@pytest.mark.parametrize("horizon", [0, T_MAX + 1])
def test_log_satisfaction_rejects_horizon_outside_declared_bound(horizon: int) -> None:
    with pytest.raises(ValidationError):
        log_satisfaction(never_spec(), torch.zeros(horizon, len(EVENTS)))


def test_log_satisfaction_rejects_a_monitor_for_another_specification() -> None:
    wrong_monitor = compile_monitor(respond_spec())
    with pytest.raises(ValidationError, match="does not match"):
        log_satisfaction(never_spec(), interior_logits(2, seed=0), wrong_monitor)


def test_conjunction_is_not_the_product_of_its_parts() -> None:
    """The failure mode `test_interior_distribution_matches_brute_force` exists to
    catch, made explicit: on `multi_property_spec` the joint probability differs
    from the product of the per-property probabilities, so any implementation
    that factorises the conjunction is measurably wrong rather than merely
    inelegant."""
    spec = multi_property_spec()
    logits = interior_logits(4, seed=7)
    joint = log_satisfaction(spec, logits).item()
    parts = sum(
        log_satisfaction(Spec(fsm=spec.fsm, properties=(prop,)), logits).item()
        for prop in spec.properties
    )
    assert joint != pytest.approx(parts, abs=1e-6)


# ---------------------------------------------------------------------------
# (iii) Hand-written boundaries, one stratum per property class.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "events", "satisfied", "why"),
    [
        (respond_spec(2), ("req0", "rel0"), True, "response arrives exactly at the deadline"),
        (respond_spec(2), ("req0", "tick"), False, "deadline index reached unanswered"),
        (respond_spec(2), ("req0",), True, "trace ends before the deadline: pending, not violated"),
        (respond_spec(2), ("req0", "tick", "rel0"), False, "already dead, a late response cannot revive"),
        (
            respond_spec(3),
            ("req0", "req0", "rel0"),
            True,
            "overlapping triggers: one response resolves both at once",
        ),
        (
            respond_spec(3),
            ("req0", "req0", "tick"),
            False,
            "overlapping triggers: the oldest deadline binds, the newer is not even due",
        ),
        (never_spec(), ("req0",), False, "Never violated on arrival"),
        (never_spec(), ("tick", "tick"), True, "never arrives"),
        (never_spec(), ("rel0",), False, "undefined event: absorbed by the sink"),
        (next_implies_spec(), ("req0",), True, "trigger lands busy"),
        (next_implies_spec(), ("tick", "req0"), False, "trigger lands idle"),
        (reach_spec(2), ("req0", "rel0"), True, "goal reached exactly at the deadline"),
        (reach_spec(2), ("req0", "tick"), False, "deadline index reached, goal missed"),
        (reach_spec(2), ("req0",), True, "trace ends in time: pending, not violated"),
        (reach_spec(3), ("tick", "req0", "rel0"), True, "goal reached with a step to spare"),
        (
            goal_under_constraint_spec(),
            ("req0", "rel0"),
            True,
            "goal reached without touching the forbidden state",
        ),
        (
            goal_under_constraint_spec(),
            ("req0", "req1", "tick"),
            False,
            "the constraint is breached even though the run is legal",
        ),
    ],
)
def test_boundary_cases(spec: Spec, events: tuple[str, ...], satisfied: bool, why: str) -> None:
    log_p = log_satisfaction(spec, hard_logits(events))
    assert (log_p.item() == 0.0) is satisfied, why
    assert check(spec, Trace(events=events)).valid is satisfied, why


def test_forbidden_initial_state_has_zero_mass_under_every_law() -> None:
    """A `Never` breached at state 0 is decided before any event, so no event
    distribution can carry mass into the satisfying set."""
    spec = _spec(
        1,
        {(0, "tick"): 0},
        {0: frozenset({"error"})},
        (Never(frozenset({"error"})),),
    )
    assert compile_monitor(spec).initial == 0  # REJECT
    for seed in range(3):
        assert log_satisfaction(spec, interior_logits(3, seed)).item() == NEG_INF


def test_goal_satisfied_at_the_initial_state_is_free() -> None:
    """The dual case, and the reason `Reach` goals carry a non-vacuity guard at
    generation (PROTOCOL.md §6): a goal already true at state 0 is satisfied by
    every trace, so it would measure nothing."""
    spec = _spec(
        1,
        {(0, "tick"): 0},
        {0: frozenset({"full"})},
        (Reach(frozenset({"full"}), 2),),
    )
    assert log_satisfaction(spec, hard_logits(("tick", "tick"))).item() == 0.0


# ---------------------------------------------------------------------------
# (iv) Undefined-event mass accounting.
# ---------------------------------------------------------------------------


def test_undefined_event_mass_is_counted_as_violation_not_renormalised() -> None:
    """From state 0 of `never_spec` only `tick` and `req0` are defined, and only
    `tick` keeps the run satisfying. At `T = 1` the satisfying mass is therefore
    *exactly* `q(tick)` -- the four undefined events are a violation, not mass to
    be renormalised away over the two legal ones.
    """
    spec = never_spec()
    logits = interior_logits(1, seed=3)
    q = torch.softmax(logits, dim=-1)
    expected = math.log(q[0, EVENTS.index("tick")].item())
    assert log_satisfaction(spec, logits).item() == pytest.approx(expected, abs=1e-12)

    # Naming the failure mode: renormalising over the two *defined* events would
    # have inflated the answer, and inflated it silently.
    tick, req0 = q[0, EVENTS.index("tick")].item(), q[0, EVENTS.index("req0")].item()
    assert math.exp(log_satisfaction(spec, logits).item()) < tick / (tick + req0)


def test_sink_is_absorbing_over_the_whole_horizon() -> None:
    """Once undefined, always undefined: a legal continuation after an undefined
    event cannot rescue the trace, because there is no re-simulated suffix."""
    spec = never_spec()
    assert log_satisfaction(spec, hard_logits(("rel0", "tick", "tick"))).item() == NEG_INF


# ---------------------------------------------------------------------------
# (v) Finite, non-zero directional derivatives at interior points.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ALL_SPECS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_directional_derivative_is_finite_nonzero_and_correct(name: str, seed: int) -> None:
    spec = ALL_SPECS[name]
    horizon = 4
    logits = interior_logits(horizon, seed).requires_grad_(True)

    value = log_satisfaction(spec, logits)
    # Interior in the value too: a saturated 0 or 1 would make a zero gradient
    # the correct answer and the test vacuous.
    assert NEG_INF < value.item() < 0.0
    value.backward()

    grad = logits.grad
    assert torch.isfinite(grad).all()
    assert grad.abs().max().item() > 1e-8

    generator = torch.Generator().manual_seed(1000 + seed)
    direction = torch.randn(horizon, len(EVENTS), generator=generator, dtype=torch.float64)
    step = 1e-6
    base = logits.detach()
    forward = log_satisfaction(spec, base + step * direction).item()
    backward = log_satisfaction(spec, base - step * direction).item()
    finite_difference = (forward - backward) / (2 * step)
    assert finite_difference == pytest.approx((grad * direction).sum().item(), rel=1e-5, abs=1e-7)


# ---------------------------------------------------------------------------
# The same two checks on the three shipped families. The tiny models above are
# built to isolate one property class each; these are the specs the rest of the
# project actually runs on, with two interacting properties and 4-7 states.
# Horizons are the largest that keep a full enumeration inside a test suite's
# patience -- a wider sweep (T = 5, 23328 traces, zero mismatches) was run once
# by hand and is not repeated on every commit.
# ---------------------------------------------------------------------------


FAMILY_SPECS = {
    "arbiter": arbiter(n_clients=2, k=4),
    "handshake": handshake(k=4),
    "bounded_counter": bounded_counter(n=4, k=4),
}


@pytest.mark.parametrize("name", sorted(FAMILY_SPECS))
def test_families_agree_with_l1_exhaustively(name: str) -> None:
    spec = FAMILY_SPECS[name]
    monitor = compile_monitor(spec)
    for events in itertools.product(EVENTS, repeat=3):
        log_p = log_satisfaction(spec, hard_logits(events), monitor)
        assert (log_p.item() == 0.0) is check(spec, Trace(events=events)).valid, events


@pytest.mark.parametrize("name", sorted(FAMILY_SPECS))
def test_families_match_brute_force_at_interior_distributions(name: str) -> None:
    spec = FAMILY_SPECS[name]
    logits = interior_logits(4, seed=11)
    assert log_satisfaction(spec, logits).item() == pytest.approx(
        brute_force_log_prob(spec, logits).item(), abs=1e-10
    )


# ---------------------------------------------------------------------------
# Compiled monitor invariants.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ALL_SPECS))
def test_reject_is_absorbing_and_no_negative_index_reaches_the_table(name: str) -> None:
    monitor = compile_monitor(ALL_SPECS[name])
    for row in monitor.delta[0]:
        assert set(row) == {0}, "REJECT must be absorbing"
    for state_rows in monitor.delta:
        for row in state_rows:
            assert all(0 <= m < monitor.n_states for m in row)


def test_monitor_sizes_match_the_declared_formulas() -> None:
    """`RespondWithin` is `k + 1` states and `Reach` is `k + 2`; the product
    collapses every rejecting tuple into one. Multi-property products remain
    subject to the separate `M_MAX` compilation gate (PROTOCOL.md §1)."""
    fsm = respond_spec().fsm
    for k in (1, 2, 3, 6, 10):
        spec = Spec(fsm=fsm, properties=(RespondWithin("req0", "grant0", k),))
        assert compile_monitor(spec).n_states == k + 1
    reach_fsm = reach_spec().fsm
    for k in (1, 2, 3, 6, 10):
        spec = Spec(fsm=reach_fsm, properties=(Reach(frozenset({"full"}), k),))
        assert compile_monitor(spec).n_states == k + 2

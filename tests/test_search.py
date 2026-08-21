"""The exact product searches are the optimality references for C4 and C6, so
they are verified exhaustively against brute force (PLAN.md Rock 5).

If `min_hamming_repair` overstated `d_opt`, C4's edit ratio `d_found / d_opt`
would flatter the learned model; if `shortest_goal_plan` overstated `len_opt`,
C6's plan-length ratio would too. Neither number is checkable after the fact, so
both are pinned here against enumeration on instances small enough to enumerate.
"""

from __future__ import annotations

import itertools

import pytest

from constrained_trace_ebm.fsm import (
    EVENTS,
    FSM,
    T_MAX,
    Spec,
    Trace,
    bounded_counter,
    derive_states,
    handshake,
)
from constrained_trace_ebm.monitors import compile_monitor
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, Reach, RespondWithin
from constrained_trace_ebm.search import is_idle, min_hamming_repair, shortest_goal_plan
from constrained_trace_ebm.validate import ValidationError


def _spec(n_states, transitions, labels, properties, goal=None) -> Spec:
    return Spec(
        fsm=FSM(n_states=n_states, transitions=transitions, initial=0, labels=labels),
        properties=properties,
        goal=goal,
    )


NEVER_SPEC = _spec(
    3,
    {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1, (1, "rel0"): 2, (2, "tick"): 2},
    {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
    (Never(frozenset({"error"})),),
)

RESPOND_SPEC = _spec(
    3,
    {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1, (1, "rel0"): 2, (2, "tick"): 0},
    {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"grant0"})},
    (RespondWithin("req0", "grant0", 2),),
)

GOAL_SPEC = _spec(
    4,
    {
        (0, "tick"): 0,
        (0, "req0"): 1,
        (0, "req1"): 3,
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
        3: frozenset({"full", "error"}),
    },
    (Never(frozenset({"error"})),),
    goal=Reach(frozenset({"full"}), 3),
)

ALL = {"never": NEVER_SPEC, "respond": RESPOND_SPEC}


def _valid_sequences(spec: Spec, horizon: int) -> list[tuple[str, ...]]:
    return [
        events
        for events in itertools.product(EVENTS, repeat=horizon)
        if check(spec, Trace(events=events)).valid
    ]


def _brute_min_hamming(spec: Spec, events: tuple[str, ...]) -> int | None:
    distances = [
        sum(a != b for a, b in zip(candidate, events))
        for candidate in _valid_sequences(spec, len(events))
    ]
    return min(distances) if distances else None


def _non_idle_cost(spec: Spec, events: tuple[str, ...]) -> int:
    """The reference implementation of PROTOCOL.md §1's idle rule, written
    independently of `search.py`: a step costs 1 unless it leaves **both** the
    FSM state and the monitor state unchanged."""
    monitor = compile_monitor(spec)
    states = derive_states(spec.fsm, events)
    monitor_state = monitor.initial
    cost = 0
    for t, event in enumerate(events):
        next_monitor = monitor.delta[monitor_state][states[t]][EVENTS.index(event)]
        if states[t + 1] != states[t] or next_monitor != monitor_state:
            cost += 1
        monitor_state = next_monitor
    return cost


def _brute_min_goal_plan(spec: Spec, horizon: int) -> int | None:
    """Brute-force reference for `shortest_goal_plan` under PROTOCOL.md §6 as
    revised: the plan's length is the **index at which the goal is first
    satisfied**, minimised over constraint-respecting horizon-length plans that
    actually arrive by `min(k, horizon)`."""
    goal, deadline = spec.goal, min(spec.goal.k, horizon)
    lengths = []
    for events in itertools.product(EVENTS, repeat=horizon):
        if not check(spec, Trace(events=events)).valid:
            continue
        states = derive_states(spec.fsm, events)
        arrival = next(
            (i for i in range(deadline + 1) if goal.props <= spec.fsm.labels.get(states[i], frozenset())),
            None,
        )
        if arrival is not None:
            lengths.append(arrival)
    return min(lengths) if lengths else None


# ---------------------------------------------------------------------------
# min_hamming_repair (C4's d_opt).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ALL))
@pytest.mark.parametrize("horizon", [2, 3])
def test_min_hamming_repair_matches_brute_force_on_every_start(name: str, horizon: int) -> None:
    """Exhaustive over *every* possible start of that length, so the zero-edit,
    one-edit and multi-edit cohorts are all covered without hand-picking them."""
    spec = ALL[name]
    for start in itertools.product(EVENTS, repeat=horizon):
        found = min_hamming_repair(spec, start)
        expected = _brute_min_hamming(spec, start)
        assert (found[1] if found else None) == expected, start


def test_min_hamming_repair_returns_zero_on_an_already_valid_trace() -> None:
    start = ("req0", "rel0")
    assert check(RESPOND_SPEC, Trace(events=start)).valid
    repaired, distance = min_hamming_repair(RESPOND_SPEC, start)
    assert distance == 0 and repaired == start


def test_min_hamming_repair_returns_an_oracle_valid_trace_at_the_claimed_distance() -> None:
    for start in itertools.product(EVENTS, repeat=3):
        found = min_hamming_repair(RESPOND_SPEC, start)
        if found is None:
            continue
        repaired, distance = found
        assert check(RESPOND_SPEC, Trace(events=repaired)).valid
        assert sum(a != b for a, b in zip(repaired, start)) == distance


def test_min_hamming_repair_is_none_when_no_trace_of_that_length_is_valid() -> None:
    # Every 1-step trace from state 0 either sinks or enters "error" via req0...
    spec = _spec(
        2,
        {(0, "req0"): 1, (1, "tick"): 1},
        {0: frozenset({"idle"}), 1: frozenset({"error"})},
        (Never(frozenset({"error"})),),
    )
    assert min_hamming_repair(spec, ("tick",)) is None


@pytest.mark.parametrize("horizon", [0, T_MAX + 1])
def test_searches_reject_horizons_outside_declared_bound(horizon: int) -> None:
    with pytest.raises(ValidationError):
        min_hamming_repair(RESPOND_SPEC, ("tick",) * horizon)
    with pytest.raises(ValidationError):
        shortest_goal_plan(GOAL_SPEC, horizon)


def test_min_hamming_repair_rejects_a_monitor_for_another_specification() -> None:
    wrong_monitor = compile_monitor(NEVER_SPEC)
    with pytest.raises(ValidationError, match="does not match"):
        min_hamming_repair(RESPOND_SPEC, ("req0", "tick"), wrong_monitor)


# ---------------------------------------------------------------------------
# shortest_goal_plan (C6's len_opt).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horizon", [2, 3, 4])
def test_shortest_goal_plan_matches_brute_force(horizon: int) -> None:
    found = shortest_goal_plan(GOAL_SPEC, horizon)
    expected = _brute_min_goal_plan(GOAL_SPEC, horizon)
    assert (found[1] if found else None) == expected


def test_shortest_goal_plan_returns_a_plan_that_reaches_the_goal_without_violating() -> None:
    plan, length = shortest_goal_plan(GOAL_SPEC, 4)
    assert check(GOAL_SPEC.planning_spec(), Trace(events=plan)).valid  # goal AND constraints
    assert check(GOAL_SPEC, Trace(events=plan)).valid  # constraints alone, too
    states = derive_states(GOAL_SPEC.fsm, plan)
    assert GOAL_SPEC.goal.props <= GOAL_SPEC.fsm.labels.get(states[length], frozenset())
    assert all(
        not GOAL_SPEC.goal.props <= GOAL_SPEC.fsm.labels.get(states[i], frozenset())
        for i in range(length)
    )  # `length` really is the FIRST arrival


def test_shortest_goal_plan_composes_the_goal_itself() -> None:
    """Passing the goal-bearing spec must not silently search the constraints
    alone -- that would return a "plan" that never reaches the goal."""
    unreachable = _spec(
        3,
        {(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 2},
        {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"full"})},
        (Never(frozenset({"error"})),),
        goal=Reach(frozenset({"full"}), 1),  # "full" is two steps away
    )
    assert shortest_goal_plan(unreachable, 3) is None


def test_shortest_goal_plan_rejects_a_spec_without_goal() -> None:
    with pytest.raises(ValidationError):
        shortest_goal_plan(RESPOND_SPEC, 2)


def test_a_goal_due_after_the_horizon_is_infeasible_not_pending() -> None:
    """The truncation convention (an undue `Reach` counts as satisfied) is right
    for verification and wrong for planning: the plan must actually arrive."""
    # "full" sits at state 3, four steps out; the horizon is 2. Under the
    # verification convention Reach(full, 5) would be *pending* at horizon 2 and
    # so count as satisfied -- a plan that never arrives.
    late = _spec(
        4,
        {(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 3, (3, "tick"): 3},
        {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"busy"}), 3: frozenset({"full"})},
        (Never(frozenset({"error"})),),
        goal=Reach(frozenset({"full"}), 5),
    )
    assert check(late.planning_spec(), Trace(events=("tick", "tick"))).valid  # pending, "satisfied"
    assert shortest_goal_plan(late, 2) is None  # but it never arrives, so: no plan


def test_a_constraint_that_binds_makes_the_optimal_plan_longer() -> None:
    """The invariant Rock 2's corpus guard rests on: with the constraint dropped
    the goal is cheaper to reach, so the planner really must work around it."""
    horizon = 4
    goal_only = shortest_goal_plan(Spec(fsm=GOAL_SPEC.fsm, properties=(), goal=GOAL_SPEC.goal), horizon)
    with_constraints = shortest_goal_plan(GOAL_SPEC, horizon)
    assert goal_only is not None and with_constraints is not None
    assert goal_only[1] == 1
    assert with_constraints[1] == 2
    assert goal_only[1] < with_constraints[1]


# ---------------------------------------------------------------------------
# "Idle" means self-loop, not the `tick` symbol.
# ---------------------------------------------------------------------------


def test_idle_needs_both_fsm_and_monitor_unchanged() -> None:
    """`tick` is a genuine action in `bounded_counter` -- it increments the
    counter -- so it is not idle there. And an FSM self-loop is not enough on its
    own: `reset` self-loops in the draining state while re-opening a
    `RespondWithin` obligation, which is real temporal work (PROTOCOL.md §1)."""
    counter = bounded_counter(n=4, k=4)
    m = compile_monitor(counter)
    assert not is_idle(counter, 0, "tick", m, m.initial)  # 0 -> 1: the counter advanced

    shake = handshake(k=4)
    ms = compile_monitor(shake)
    assert is_idle(shake, 0, "tick", ms, ms.initial)  # 0 -> 0, monitor unmoved
    assert not is_idle(shake, 0, "req0", ms, ms.initial)

    # The self-loop that is not idle: draining --reset--> draining re-arms the
    # obligation, so the monitor state moves even though the FSM state does not.
    draining = 4 + 1
    states = derive_states(counter.fsm, ("reset",))
    assert states[1] == draining and counter.fsm.transitions[(draining, "reset")] == draining
    after = m.delta[m.initial][counter.fsm.initial][EVENTS.index("reset")]
    assert not is_idle(counter, draining, "reset", m, after)


def test_padding_a_plan_with_idle_steps_does_not_change_its_cost() -> None:
    """Why the metric counts non-idle actions at all (PROTOCOL.md §6): otherwise
    a longer horizon would look like a worse plan."""
    short = shortest_goal_plan(GOAL_SPEC, 4)
    longer = shortest_goal_plan(GOAL_SPEC, 6)
    assert short is not None and longer is not None
    assert short[1] == longer[1]


def test_plan_length_does_not_saturate_at_the_horizon() -> None:
    """Why PROTOCOL.md §6 was revised: counting non-idle actions made `len_opt`
    hit the horizon whenever an obligation countdown kept the monitor moving, so
    C6's ratio was trivially <= 1. Steps-to-goal is bounded by `k`."""
    plan, length = shortest_goal_plan(GOAL_SPEC, 12)
    assert len(plan) == 12
    assert length <= GOAL_SPEC.goal.k < 12

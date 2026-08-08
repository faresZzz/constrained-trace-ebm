"""Exact product-automaton searches: the optimality references for C4 and C6.

Both references use the same layered product graph
`(t, FSM state, product-monitor state)`, but ask different exact questions:

| Search | Exact query | Supplies |
|---|---|---|
| `shortest_goal_plan` | binary search for the earliest feasible `Reach` deadline | C6's `len_opt`, and goal feasibility |
| `min_hamming_repair` | Dijkstra, edge cost 0 if the event matches the start trace and 1 otherwise | C4's `d_opt`, and budget feasibility |

They are **references, not competitors**: exact and milliseconds fast at this
scale (PLAN.md, "Known weaknesses" 10). Nothing in this project ever claims to
beat them; they exist so that "how far from optimal" is a measurable number.

**"Idle" means the product state does not move** -- neither the FSM state nor the
monitor state (PROTOCOL.md §1). It remains part of the corpus non-vacuity guard;
C6's plan length is now the first goal-satisfaction index, not a count of non-idle
actions. Two weaker idle readings were rejected: `event == "tick"`, because `tick`
is a genuine action in `bounded_counter` where it increments the counter; and
"the FSM self-loops", because `reset` self-loops in that family's draining state
while re-opening a `RespondWithin` obligation -- real temporal work.

The sink and the rejecting monitor state are **never expanded**: both are
absorbing and unacceptable, so no path through them can ever be accepted, and
pruning them keeps `SINK` out of the search entirely.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence

from constrained_trace_ebm.fsm import EVENTS, T_MAX, Spec
from constrained_trace_ebm.monitors import REJECT, ProductMonitor, compile_monitor
from constrained_trace_ebm.properties import Reach
from constrained_trace_ebm.validate import ValidationError

_EVENT_INDEX = {event: i for i, event in enumerate(EVENTS)}

# (step, fsm_state, monitor_state, event) -> cost. The monitor state is passed
# because "idle" is defined on the *product* state, not the FSM state alone.
CostFn = Callable[[int, int, int, str], int]


def _FREE(_step: int, _state: int, _monitor_state: int, _event: str) -> int:
    """Zero-cost edges: turns `_min_cost_plan` into a pure feasibility query."""
    return 0


def _min_cost_plan(
    spec: Spec, horizon: int, cost: CostFn, monitor: ProductMonitor | None
) -> tuple[tuple[str, ...], int] | None:
    """The cheapest `horizon`-length event sequence the spec accepts, as
    `(events, cost)`, or `None` if the spec accepts no sequence of that length.

    Dijkstra rather than plain BFS because the cost functions are 0/1-weighted,
    not unit: an idle step and a matching event are both free.
    """
    if not 1 <= horizon <= T_MAX:
        raise ValidationError(f"horizon {horizon} outside 1..T_MAX={T_MAX}")
    compiled = compile_monitor(spec)
    if monitor is not None and monitor != compiled:
        raise ValidationError("provided monitor does not match the specification")
    monitor = compiled
    fsm = spec.fsm

    start = (0, fsm.initial, monitor.initial)
    if monitor.initial == REJECT:
        return None  # a constraint is already breached at state 0
    best: dict[tuple[int, int, int], int] = {start: 0}
    came_from: dict[tuple[int, int, int], tuple[tuple[int, int, int], str]] = {}
    heap: list[tuple[int, tuple[int, int, int]]] = [(0, start)]

    while heap:
        distance, node = heapq.heappop(heap)
        if distance > best.get(node, distance + 1):
            continue
        step, state, monitor_state = node
        if step == horizon:
            return _reconstruct(came_from, node), distance

        for event_index, event in enumerate(EVENTS):
            target = fsm.transitions.get((state, event))
            if target is None:
                continue  # undefined: absorbed by the sink, never acceptable
            next_monitor = monitor.delta[monitor_state][state][event_index]
            if next_monitor == REJECT:
                continue  # absorbing rejection, likewise
            neighbour = (step + 1, target, next_monitor)
            candidate = distance + cost(step, state, monitor_state, event)
            if candidate < best.get(neighbour, candidate + 1):
                best[neighbour] = candidate
                came_from[neighbour] = (node, event)
                heapq.heappush(heap, (candidate, neighbour))
    return None


def _reconstruct(
    came_from: dict[tuple[int, int, int], tuple[tuple[int, int, int], str]],
    node: tuple[int, int, int],
) -> tuple[str, ...]:
    events: list[str] = []
    while node in came_from:
        node, event = came_from[node]
        events.append(event)
    return tuple(reversed(events))


def is_idle(spec: Spec, state: int, event: str, monitor: ProductMonitor, monitor_state: int) -> bool:
    """A step is idle when it changes **neither the FSM state nor the monitor
    state** (PROTOCOL.md §1).

    An FSM self-loop alone is not enough. In `bounded_counter`'s draining state
    `reset` self-loops but re-opens a `RespondWithin` obligation: real temporal
    work, which a self-loop-only rule would price at zero and let a planner do
    for free. Requiring the monitor to be unchanged too makes "nothing happened"
    mean nothing happened to *either* component of the product state.
    """
    if spec.fsm.transitions.get((state, event)) != state:
        return False
    return monitor.delta[monitor_state][state][_EVENT_INDEX[event]] == monitor_state


def shortest_goal_plan(spec: Spec, horizon: int) -> tuple[tuple[str, ...], int] | None:
    """`(plan, steps_to_goal)` for the constraint-respecting plan that reaches
    `spec.goal` **soonest**, or `None` if no such plan exists inside `horizon`.
    C6's `len_opt` and its feasibility oracle (PROTOCOL.md §6.3).

    Pass the spec **with its goal still in `spec.goal`**: the conjunction is
    composed here. Passing a goal-bearing spec to the generic search would have
    silently ignored `.goal` and returned a "plan" that never reaches it.

    **Length is the index at which the goal is first satisfied**, not a count of
    non-idle actions (PROTOCOL.md §6, revised 2026-07-28). Both defeat
    idle-padding, which is the stated purpose, but the non-idle count *saturated*:
    an open `RespondWithin` countdown moves the monitor at every step, so no step
    was idle and `len_opt` hit the horizon for 53% of goal-carrying specs,
    making C6's ratio trivially <= 1. Steps-to-goal is bounded by `k` instead, and
    is the natural reading of "plan length".

    The plan must **actually arrive**: the truncation convention that lets an
    undue `Reach` count as satisfied is right for verification and wrong here, so
    the deadline is tightened to `min(k, horizon)`, an index always present in the
    trace.
    """
    if spec.goal is None:
        raise ValidationError("shortest_goal_plan needs a spec carrying a goal")
    fsm = spec.fsm
    deadline = min(spec.goal.k, horizon)

    # `Reach(props, 0)` is unexpressible (`k >= 1`), so the already-there case is
    # tested directly: any constraint-respecting plan of the horizon will do.
    if spec.goal.props <= fsm.labels.get(fsm.initial, frozenset()):
        found = _min_cost_plan(spec, horizon, _FREE, None)
        return (found[0], 0) if found is not None else None

    # The smallest deadline the goal can still be met under *is* the first index
    # at which it is reached. Feasibility is monotone in `d` -- a plan arriving by
    # `d` also arrives by `d + 1`, and the constraints are unchanged -- so binary
    # search finds it exactly in O(log k) feasibility queries rather than k.
    def feasible(d: int) -> tuple[tuple[str, ...], int] | None:
        probe = Spec(fsm=fsm, properties=spec.properties + (Reach(spec.goal.props, d),))
        return _min_cost_plan(probe, horizon, _FREE, None)

    if feasible(deadline) is None:
        return None  # unreachable even at the latest admissible deadline
    low, high, best = 1, deadline, None
    while low <= high:
        mid = (low + high) // 2
        found = feasible(mid)
        if found is not None:
            best, high = (found[0], mid), mid - 1
        else:
            low = mid + 1
    return best


def min_hamming_repair(
    spec: Spec, events: Sequence[str], monitor: ProductMonitor | None = None
) -> tuple[tuple[str, ...], int] | None:
    """`(repaired_events, edit_distance)` for the oracle-valid trace at minimum
    event-level Hamming distance from `events`, or `None` if the spec accepts no
    trace of that length. This is C4's `d_opt` and its budget-feasibility oracle
    (PROTOCOL.md §6.3). Returns distance 0 when `events` is already valid."""
    return _min_cost_plan(
        spec, len(events), lambda t, _s, _m, e: 0 if e == events[t] else 1, monitor
    )

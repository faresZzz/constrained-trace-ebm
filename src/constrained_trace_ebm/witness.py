"""Exact witness search over any valid `Spec`.

Extracted verbatim out of `corpus.py` (Rock 2's frozen-priors generator):
`corpus.py` couples this machinery to one specific generation strategy --
frozen priors, an acceptance pipeline, a rejection-sampling loop -- that is
due to be replaced. Everything in this module is the part of that file which
must survive the replacement unchanged, because none of it depends on how its
`Spec` argument was produced. It assumes nothing about origin -- not the
rejection-sampling generator, not a handcrafted family, not whatever
generator replaces either -- only that the spec is valid. Splitting it out
before the generator is replaced, rather than after, is what makes that
independence a property of the code, not just an intention about it.

**What lives here.** For each of the four trace tiers ("pos", "t1", "t2",
"t3"), an *exact* witness construction: forward safe-layers plus a backward
legal-suffix reconstruction compute the declared feasible set of witness
positions exactly, then draw uniformly from it, rather than reporting
whatever a biased search happens to find first. See
`_t1_witness_and_feasible`/`_t2_witness_and_feasible`/
`_t3_witness_and_feasible` for the tier-specific constructions this replaced:
a fixed shortest-BFS-path index for T2 (measured at 85% mass on positions 0-1
out of a horizon of 14) and a randomised multi-draw search for T3 (measured
with a 42% top-2 share concentrated at steps 4-5). T3's exact construction
runs the same algorithm over the product of the `RespondWithin` target's own
compiled monitor and every other constraint's monitor -- the "live obligation
state" an earlier version of this machinery claimed would be too expensive to
track is exactly what `monitors.compile_monitor` already computes.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from constrained_trace_ebm.fsm import EVENTS, FSM, Spec, Trace
from constrained_trace_ebm.monitors import REJECT, ProductMonitor, compile_monitor
from constrained_trace_ebm.oracle import check, violated_property_ids
from constrained_trace_ebm.properties import Never, RespondWithin
from constrained_trace_ebm.traces import sample_positive

WITNESS_EXHAUSTIVE_LIMIT = 50_000  # len(EVENTS)**horizon at or below this is enumerated, not sampled
WITNESS_SAMPLE_BUDGET = 300  # PROTOCOL.md §1.1: draws allowed per stochastic witness search (only "pos" still uses one -- T1/T2/T3 are exact)


def _matches_tier(spec: Spec, events: tuple[str, ...], tier: str) -> bool:
    """Whether `events` witnesses `tier`. `check`'s own priority order (`oracle.py`
    module docstring, point 1) already guarantees that a `"never:"`/`"respond:"`
    violation cannot be reported unless every transition in the trace was legal
    -- the transition check runs first and pre-empts property checks -- so
    there is no need for a second, redundant `all_transitions_legal` call here.
    """
    verdict = check(spec, Trace(events=events))
    if tier == "pos":
        return verdict.valid
    if tier == "t1":
        return not verdict.valid and verdict.violated == "transition"
    if tier == "t2":
        return not verdict.valid and (verdict.violated or "").startswith("never:")
    if tier == "t3":
        return not verdict.valid and (verdict.violated or "").startswith("respond:")
    raise ValueError(f"unknown tier {tier!r}")


def _never_forbidden_states(fsm: FSM, prop: Never) -> set[int]:
    return {state for state, label in fsm.labels.items() if prop.props <= label}


def _pos_witness(spec: Spec, horizon: int, rng: random.Random) -> tuple[str, ...] | None:
    """A length-`horizon` positive (valid) witness: exhaustive enumeration when
    the event alphabet is small enough to enumerate outright, else guided
    rejection sampling via `sample_positive`. `pos` has no violation index to
    make feasible-and-uniform (Defect 1) -- there is nothing to steer towards
    beyond "any legal, property-respecting walk" -- so it keeps this original
    exhaustive-or-sampled strategy unchanged.
    """
    if len(EVENTS) ** horizon <= WITNESS_EXHAUSTIVE_LIMIT:
        matches = [seq for seq in itertools.product(EVENTS, repeat=horizon) if _matches_tier(spec, seq, "pos")]
        return tuple(rng.choice(matches)) if matches else None
    try:
        events = sample_positive(spec, horizon, rng, max_attempts=WITNESS_SAMPLE_BUDGET).events
    except RuntimeError:
        return None
    return events if _matches_tier(spec, events, "pos") else None


def _reachable_at_step(fsm: FSM, horizon: int) -> list[set[int]]:
    """`layer[t]` = states reachable via *some* legal walk of exactly `t` steps
    from the initial state, `t` in `0..horizon-1` -- no Never-forbidden
    filtering, since a T1 (illegal-transition) witness only needs the prefix's
    *events* to be legal: passing through a Never-forbidden state along the
    way does not change the transition-check's verdict (`oracle.py`:
    transition legality is checked over the whole trace and pre-empts property
    checks either way)."""
    layers: list[set[int]] = [{fsm.initial}]
    for _ in range(1, horizon):
        nxt: set[int] = set()
        for s in layers[-1]:
            for e in EVENTS:
                target = fsm.transitions.get((s, e))
                if target is not None:
                    nxt.add(target)
        layers.append(nxt)
    return layers


def _safe_layers(fsm: FSM, forbidden: set[int], horizon: int) -> list[set[int]]:
    """`layer[t]` = states reachable via a legal walk of exactly `t` steps from
    the initial state where *every* state visited (including `layer[t]`
    itself) is outside `forbidden` -- the forward half of Defect 1's T2
    algorithm (module docstring). `layer[0]` is `{initial}` only when `initial`
    itself is not forbidden; callers must check that before using this."""
    layers: list[set[int]] = [{fsm.initial}]
    for _ in range(1, horizon):
        nxt: set[int] = set()
        for s in layers[-1]:
            for e in EVENTS:
                target = fsm.transitions.get((s, e))
                if target is not None and target not in forbidden:
                    nxt.add(target)
        layers.append(nxt)
    return layers


def _can_walk_table(fsm: FSM, horizon: int) -> list[set[int]]:
    """`table[r]` = states from which `r` further legal steps can be taken --
    the backward half of Defect 1's T2 algorithm (module docstring). Computed
    generically (not assumed): a state with a legal outgoing edge into
    `table[r-1]` can walk `r` steps; `table[0]` is every state (0 steps is
    always possible)."""
    table: list[set[int]] = [set(range(fsm.n_states))]
    for _ in range(1, horizon + 1):
        prev = table[-1]
        table.append(
            {
                s
                for s in range(fsm.n_states)
                if any(fsm.transitions.get((s, e)) in prev for e in EVENTS if (s, e) in fsm.transitions)
            }
        )
    return table


def _reconstruct_backward(
    fsm: FSM, layers: list[set[int]], length: int, end_state: int, rng: random.Random
) -> tuple[str, ...]:
    """Walk backward through `layers` (`layers[t]` = states reachable at step
    `t`, per `_reachable_at_step`/`_safe_layers`) from `end_state` at step
    `length` to the initial state at step 0, choosing a random legal
    predecessor at each layer. Shared by the T1 and T2 exact-witness
    reconstructions (Defect 1, module docstring)."""
    events_rev: list[str] = []
    cur = end_state
    for t in range(length, 0, -1):
        preds = [(p, e) for p in layers[t - 1] for e in EVENTS if fsm.transitions.get((p, e)) == cur]
        p, e = rng.choice(preds)
        events_rev.append(e)
        cur = p
    return tuple(reversed(events_rev))


def _legal_walk_via_can_walk(
    fsm: FSM, start: int, length: int, can_walk: list[set[int]], rng: random.Random
) -> tuple[str, ...]:
    """A legal walk of exactly `length` steps from `start`, at each step only
    choosing among events whose target can still complete the remaining
    steps (`can_walk`) -- guarantees the walk never gets stuck, unlike a
    plain uniform random legal walk over an FSM that may have dead ends."""
    state = start
    events: list[str] = []
    for i in range(length):
        remaining_after = length - i - 1
        options = [
            e
            for e in EVENTS
            if (state, e) in fsm.transitions and fsm.transitions[(state, e)] in can_walk[remaining_after]
        ]
        event = rng.choice(options)
        events.append(event)
        state = fsm.transitions[(state, event)]
    return tuple(events)


def _other_constraint_monitor(spec: Spec, never_prop: Never) -> ProductMonitor | None:
    """The product monitor of every constraint *except* the `Never` being
    witnessed, or `None` when there is none. Used by the T2 construction to keep
    a second property from firing first and stealing the verdict."""
    others = tuple(prop for prop in spec.properties if prop is not never_prop)
    return compile_monitor(Spec(fsm=spec.fsm, properties=others)) if others else None


def _safe_layers_with_monitor(
    fsm: FSM, forbidden: set[int], horizon: int, monitor: ProductMonitor | None
) -> list[set[tuple[int, int | None]]] | None:
    """`layer[t]` = `(state, monitor_state)` pairs reachable in exactly `t` legal
    steps with every visited state outside `forbidden` **and** `monitor` never
    rejecting. `None` when the monitor already rejects at the initial state.

    The monitor component is `None` throughout when there is no other
    constraint; it is never compared in that case."""
    initial_monitor = None if monitor is None else monitor.initial
    if monitor is not None and initial_monitor == REJECT:
        return None
    layers: list[set[tuple[int, int | None]]] = [{(fsm.initial, initial_monitor)}]
    for _ in range(1, horizon):
        nxt: set[tuple[int, int | None]] = set()
        for state, monitor_state in layers[-1]:
            for event_index, event in enumerate(EVENTS):
                target = fsm.transitions.get((state, event))
                if target is None or target in forbidden:
                    continue
                next_monitor = None if monitor is None else monitor.delta[monitor_state][state][event_index]
                if monitor is not None and next_monitor == REJECT:
                    continue
                nxt.add((target, next_monitor))
        layers.append(nxt)
    return layers


def _reconstruct_backward_with_monitor(
    fsm: FSM,
    layers: list[set[tuple[int, int | None]]],
    length: int,
    end_node: tuple[int, int | None],
    monitor: ProductMonitor | None,
    rng: random.Random,
) -> tuple[str, ...]:
    """`_reconstruct_backward` over `(state, monitor_state)` nodes: a predecessor
    must reach the successor's state *and* its monitor component, otherwise the
    reconstructed prefix could rejoin the node by a route on which the other
    constraint already fired."""
    events_rev: list[str] = []
    current = end_node
    for t in range(length, 0, -1):
        predecessors = []
        for node in layers[t - 1]:
            state, monitor_state = node
            for event_index, event in enumerate(EVENTS):
                if fsm.transitions.get((state, event)) != current[0]:
                    continue
                next_monitor = None if monitor is None else monitor.delta[monitor_state][state][event_index]
                if next_monitor == current[1]:
                    predecessors.append((node, event))
        current, event = rng.choice(predecessors)
        events_rev.append(event)
    return tuple(reversed(events_rev))


def _t1_witness_and_feasible(
    spec: Spec, horizon: int, rng: random.Random
) -> tuple[tuple[str, ...], int, list[int]] | None:
    """Exact-then-uniform T1 witness construction (Defect 1, module docstring):
    the declared feasible set is every step `t` at which some legally-reached
    state (`_reachable_at_step`) has an undefined event, drawn uniformly --
    replacing the old `_random_illegal_walk`'s implicit (already-uniform, but
    undeclared and unverified) choice of `t`. Returns `(events, t, feasible)`,
    or `None` if no step is feasible at all.
    """
    fsm = spec.fsm
    layers = _reachable_at_step(fsm, horizon)

    feasible = [t for t in range(horizon) if any(any((s, e) not in fsm.transitions for e in EVENTS) for s in layers[t])]
    if not feasible:
        return None

    t = rng.choice(feasible)
    candidates = [(s, e) for s in layers[t] for e in EVENTS if (s, e) not in fsm.transitions]
    s, bad_event = rng.choice(candidates)

    prefix_events = _reconstruct_backward(fsm, layers, t, s, rng)
    suffix_events = tuple(rng.choice(EVENTS) for _ in range(horizon - t - 1))  # irrelevant: sink is absorbing
    events = prefix_events + (bad_event,) + suffix_events

    verdict = check(spec, Trace(events=events))
    assert not verdict.valid and verdict.violated == "transition" and verdict.violation_index == t, (
        f"_t1_witness_and_feasible: constructed witness disagrees with oracle.check: t={t}, verdict={verdict}"
    )
    assert t in feasible, f"_t1_witness_and_feasible: chosen index t={t} not in declared feasible={feasible}"
    return events, t, feasible


def _t2_witness_and_feasible(
    spec: Spec, horizon: int, rng: random.Random
) -> tuple[tuple[str, ...], int, list[int]] | None:
    """Exact-then-uniform T2 witness construction (Defect 1, module docstring):
    forward safe layers (`_safe_layers`) plus a backward legal-suffix table
    (`_can_walk_table`) give the *exact* declared feasible set of violation
    state-indices `j` (1 <= j <= horizon) -- `j` is feasible iff some state
    `s` in `safe[j-1]` has a legal edge into a forbidden state whose remaining
    `horizon - j` steps can still be walked legally. `j` is drawn uniformly
    from that set, so the resulting histogram is uniform by construction, not
    approximately so -- replacing `corrupt_t2`'s fixed shortest-BFS-path index
    (the actual bug this fixes: 85% of witnesses sat at position 0 or 1 out of
    a horizon of 14). `j` itself is a *state* index (1 <= j <= horizon); the
    returned witness index and feasible set are both converted to `oracle.py`'s
    step-index space (`j - 1`) before returning (Defect 1 -- the earlier version
    returned a step-indexed witness alongside a state-indexed feasible set, two
    different index spaces under one name). Returns `None` if the initial state
    is itself Never-forbidden (no T2 witness exists at any horizon).
    """
    fsm = spec.fsm
    never_prop = next(p for p in spec.properties if isinstance(p, Never))
    forbidden = _never_forbidden_states(fsm, never_prop)

    if fsm.initial in forbidden:
        return None

    # Avoiding the forbidden states is *not* enough. `oracle.check` returns the
    # violation with the smallest step index across all properties, so a spec's
    # `RespondWithin` deadline expiring before step `j - 1` would make the
    # verdict a `respond:` violation and the trace a T3, not a T2. So the safe
    # layers track the product monitor of every *other* constraint and require
    # it to stay non-rejecting through state index `j`: its earliest possible
    # violation is then step `j`, strictly later than the `Never` witness at
    # step `j - 1`, so the Never violation is the one reported.
    other = _other_constraint_monitor(spec, never_prop)
    can_walk = _can_walk_table(fsm, horizon)
    safe = _safe_layers_with_monitor(fsm, forbidden, horizon, other)
    if safe is None:
        return None

    feasible: list[int] = []
    edges_by_j: dict[int, list[tuple[tuple[int, int | None], str, int]]] = {}
    for j in range(1, horizon + 1):
        edges = []
        for node in safe[j - 1]:
            state, monitor_state = node
            for event_index, event in enumerate(EVENTS):
                target = fsm.transitions.get((state, event))
                if target not in forbidden or target not in can_walk[horizon - j]:
                    continue
                if other is not None and other.delta[monitor_state][state][event_index] == REJECT:
                    continue  # another constraint fires here too; the verdict would be ambiguous
                edges.append((node, event, target))
        if edges:
            feasible.append(j)
            edges_by_j[j] = edges

    if not feasible:
        return None

    j = rng.choice(feasible)
    node, e, target = rng.choice(edges_by_j[j])

    prefix_events = _reconstruct_backward_with_monitor(fsm, safe, j - 1, node, other, rng)
    suffix_events = _legal_walk_via_can_walk(fsm, target, horizon - j, can_walk, rng)
    events = prefix_events + (e,) + suffix_events

    verdict = check(spec, Trace(events=events))
    assert not verdict.valid and (verdict.violated or "").startswith("never:") and verdict.violation_index == j - 1, (
        f"_t2_witness_and_feasible: constructed witness disagrees with oracle.check: j={j}, verdict={verdict}"
    )
    feasible_steps = [f - 1 for f in feasible]  # Defect 1: convert state-index feasible set to step-index space
    assert (j - 1) in feasible_steps, (
        f"_t2_witness_and_feasible: chosen index {j - 1} not in declared feasible={feasible_steps}"
    )
    return events, j - 1, feasible_steps


def _can_walk_safe_table(fsm: FSM, forbidden: set[int], horizon: int) -> list[set[int]]:
    """`table[r]` = states, themselves outside `forbidden`, from which `r`
    further legal steps can be taken **without ever entering `forbidden`**
    (Defect 2's T3 suffix table -- unlike `_can_walk_table`, which ignores
    `forbidden` entirely because T2's suffix runs *after* the Never witness
    already fired and so doesn't need to dodge it again). `table[0]` is every
    non-forbidden state (0 further steps is trivially safe as long as the
    state itself is not forbidden); `table[r]` additionally requires a legal
    edge into `table[r-1]`."""
    safe_states = {s for s in range(fsm.n_states) if s not in forbidden}
    table: list[set[int]] = [safe_states]
    for _ in range(1, horizon + 1):
        prev = table[-1]
        table.append(
            {
                s
                for s in safe_states
                if any(fsm.transitions.get((s, e)) in prev for e in EVENTS if (s, e) in fsm.transitions)
            }
        )
    return table


def _legal_walk_via_can_walk_safe(
    fsm: FSM, start: int, length: int, can_walk_safe: list[set[int]], rng: random.Random
) -> tuple[str, ...]:
    """`_legal_walk_via_can_walk`, but every step must also land inside
    `can_walk_safe` (which already excludes `forbidden` states by
    construction) -- the forbidden-free suffix Defect 2 requires for T3."""
    state = start
    events: list[str] = []
    for i in range(length):
        remaining_after = length - i - 1
        options = [
            e
            for e in EVENTS
            if (state, e) in fsm.transitions and fsm.transitions[(state, e)] in can_walk_safe[remaining_after]
        ]
        event = rng.choice(options)
        events.append(event)
        state = fsm.transitions[(state, event)]
    return tuple(events)


def _reconstruct_backward_t3(
    fsm: FSM,
    layers: list[set[tuple[int, int, int | None]]],
    length: int,
    end_node: tuple[int, int, int | None],
    target_monitor: ProductMonitor,
    others: ProductMonitor | None,
    rng: random.Random,
) -> tuple[str, ...]:
    """`_reconstruct_backward_with_monitor` over the three-component
    `(fsm_state, m_target, m_others)` node Defect 2's T3 construction uses: a
    predecessor must reach the successor's state *and* both monitor
    components."""
    events_rev: list[str] = []
    current = end_node
    for t in range(length, 0, -1):
        predecessors = []
        for node in layers[t - 1]:
            state, m_target, m_others = node
            for event_index, event in enumerate(EVENTS):
                if fsm.transitions.get((state, event)) != current[0]:
                    continue
                next_target = target_monitor.delta[m_target][state][event_index]
                if next_target != current[1]:
                    continue
                next_others = None if others is None else others.delta[m_others][state][event_index]
                if next_others != current[2]:
                    continue
                predecessors.append((node, event))
        current, event = rng.choice(predecessors)
        events_rev.append(event)
    return tuple(reversed(events_rev))


def _t3_witness_and_feasible(
    spec: Spec, horizon: int, rng: random.Random
) -> tuple[tuple[str, ...], int, list[int]] | None:
    """Exact-then-uniform T3 witness construction (Defect 2): the same
    forward-safe-layers + backward-legal-suffix strategy as T1/T2, over the
    product of the `RespondWithin` target's *own* compiled monitor (whose
    REJECT transition *is* the deadline firing -- exactly the "live
    obligation state" the old docstring said would be needed) and every
    other constraint's monitor, so a `Never` firing first can never be
    mistaken for the `RespondWithin` witness this function is building.

    Node = `(fsm_state, m_target, m_others)`. `j` (a *state* index) is
    feasible iff some node at layer `j - 1` has a defined-event edge whose
    target makes `m_target` REJECT while `m_others` stays non-REJECT and the
    target state is outside `forbidden` (the states a `Never` in `others`
    would forbid), *and* a legal walk of the remaining `horizon - j` steps
    exists that never re-enters `forbidden` (`_can_walk_safe_table` --
    T3 requires "every event legal, no forbidden state" over the whole
    trace, so the suffix must dodge `forbidden` too, unlike T2's suffix which
    runs after the Never witness already fired). Returns `(events, j - 1,
    feasible)` in step-index space, or `None` if no step is feasible.
    """
    fsm = spec.fsm
    target = next(p for p in spec.properties if isinstance(p, RespondWithin))
    target_monitor = compile_monitor(Spec(fsm=fsm, properties=(target,)))
    other_props = tuple(p for p in spec.properties if p is not target)
    others = compile_monitor(Spec(fsm=fsm, properties=other_props)) if other_props else None

    never_prop = next((p for p in spec.properties if isinstance(p, Never)), None)
    forbidden = _never_forbidden_states(fsm, never_prop) if never_prop is not None else set()

    if fsm.initial in forbidden or target_monitor.initial == REJECT or (others is not None and others.initial == REJECT):
        return None

    can_walk_safe = _can_walk_safe_table(fsm, forbidden, horizon)

    layers: list[set[tuple[int, int, int | None]]] = [
        {(fsm.initial, target_monitor.initial, None if others is None else others.initial)}
    ]
    for _ in range(1, horizon):
        nxt: set[tuple[int, int, int | None]] = set()
        for state, m_target, m_others in layers[-1]:
            for event_index, event in enumerate(EVENTS):
                target_state = fsm.transitions.get((state, event))
                if target_state is None or target_state in forbidden:
                    continue
                next_target = target_monitor.delta[m_target][state][event_index]
                if next_target == REJECT:
                    continue
                next_others = None if others is None else others.delta[m_others][state][event_index]
                if others is not None and next_others == REJECT:
                    continue
                nxt.add((target_state, next_target, next_others))
        layers.append(nxt)

    feasible: list[int] = []
    edges_by_j: dict[int, list[tuple[tuple[int, int, int | None], str, int]]] = {}
    for j in range(1, horizon + 1):
        edges = []
        for node in layers[j - 1]:
            state, m_target, m_others = node
            for event_index, event in enumerate(EVENTS):
                target_state = fsm.transitions.get((state, event))
                if target_state is None or target_state in forbidden:
                    continue
                next_target = target_monitor.delta[m_target][state][event_index]
                if next_target != REJECT:
                    continue  # the deadline must fire exactly here, not before or after
                next_others = None if others is None else others.delta[m_others][state][event_index]
                if others is not None and next_others == REJECT:
                    continue  # another constraint fires at the same step; the verdict would be ambiguous
                if target_state not in can_walk_safe[horizon - j]:
                    continue
                edges.append((node, event, target_state))
        if edges:
            feasible.append(j)
            edges_by_j[j] = edges

    if not feasible:
        return None

    j = rng.choice(feasible)
    node, e, target_state = rng.choice(edges_by_j[j])

    prefix_events = _reconstruct_backward_t3(fsm, layers, j - 1, node, target_monitor, others, rng)
    suffix_events = _legal_walk_via_can_walk_safe(fsm, target_state, horizon - j, can_walk_safe, rng)
    events = prefix_events + (e,) + suffix_events

    verdict = check(spec, Trace(events=events))
    assert not verdict.valid and verdict.violated == target.id() and verdict.violation_index == j - 1, (
        f"_t3_witness_and_feasible: constructed witness disagrees with oracle.check: j={j}, verdict={verdict}"
    )
    feasible_steps = [f - 1 for f in feasible]
    assert (j - 1) in feasible_steps, (
        f"_t3_witness_and_feasible: chosen index {j - 1} not in declared feasible={feasible_steps}"
    )
    return events, j - 1, feasible_steps


def tier_witnesses_full(
    spec: Spec, horizon: int, rng: random.Random
) -> dict[str, tuple[tuple[str, ...], int | None, list[int]]] | None:
    """Per-tier `(witness events, oracle step index, exact feasible positions)`
    for each of `"pos"`, `"t1"`, `"t2"`, `"t3"`, or `None` if any tier is
    unconstructible. `"pos"` has no index (`None`, `[]` -- there is no
    violation to index). All three negative tiers' feasible sets are now
    *exact* (Defect 2: T3 no longer samples -- see `_t3_witness_and_feasible`).
    """
    pos_events = _pos_witness(spec, horizon, rng)
    if pos_events is None:
        return None
    t1_result = _t1_witness_and_feasible(spec, horizon, rng)
    if t1_result is None:
        return None
    t2_result = _t2_witness_and_feasible(spec, horizon, rng)
    if t2_result is None:
        return None
    t3_result = _t3_witness_and_feasible(spec, horizon, rng)
    if t3_result is None:
        return None
    return {
        "pos": (pos_events, None, []),
        "t1": t1_result,
        "t2": t2_result,
        "t3": t3_result,
    }


def tier_witnesses(spec: Spec, horizon: int, rng: random.Random) -> dict[str, tuple[str, ...]] | None:
    """An event sequence of length exactly `horizon` witnessing each of
    `"pos"`, `"t1"`, `"t2"`, `"t3"`, or `None` if any tier has no witness.
    Thin projection over `tier_witnesses_full` -- kept as its own function
    since it is exercised directly by `tests/test_corpus.py`.
    """
    full = tier_witnesses_full(spec, horizon, rng)
    return None if full is None else {tier: events for tier, (events, _idx, _feasible) in full.items()}


def _reachable_states(fsm: FSM) -> set[int]:
    visited = {fsm.initial}
    frontier = [fsm.initial]
    while frontier:
        state = frontier.pop()
        for event in EVENTS:
            target = fsm.transitions.get((state, event))
            if target is not None and target not in visited:
                visited.add(target)
                frontier.append(target)
    return visited


def _all_idle_trace_satisfies_goal(spec: Spec, horizon: int) -> bool:
    """Whether a trace that never leaves the initial state already satisfies the
    goal -- PROTOCOL.md §6's third non-vacuity guard.

    **Fixed 2026-08-08: this used to over-reject silently.** The previous body
    built `Spec(fsm=fsm, properties=(), goal=spec.goal)` and asked `oracle.check`
    whether the all-idle trace was `valid`. But `oracle.check` evaluates
    `spec.properties` and *never* `spec.goal` -- that asymmetry is the whole
    reason `safety_hash` excludes the goal -- so the constructed spec carried no
    properties at all and `check` returned `valid=True` for any FSM-legal trace.
    The guard therefore fired for **every** spec whose initial state happens to
    have a self-loop, whatever its goal, and those specs were dropped from the v1
    corpus with the reason `goal_satisfied_by_all_idle_trace`. Nothing failed;
    the corpus just quietly lost a class of specs. Measured on the replacement
    pipeline: 37 of 50 sampled roots were rejected for this reason alone.

    The goal must therefore be evaluated *as a property*. An all-idle trace stays
    in `fsm.initial` at every step, so `Reach(props, k)` holds along it exactly
    when `props` holds at the initial state -- which makes this guard provably
    equivalent to the initial-state guard that precedes it. It is kept as a
    separate, explicit check because it is a separate clause of the protocol, and
    because the equivalence is an argument about the FSM rather than something
    the code makes evident on its own.
    """
    fsm = spec.fsm
    self_loop_event = next((e for e in EVENTS if fsm.transitions.get((fsm.initial, e)) == fsm.initial), None)
    if self_loop_event is None:
        return False  # no all-idle trace of this length exists at all
    goal_as_property = Spec(fsm=fsm, properties=(spec.goal,), goal=None)
    return check(goal_as_property, Trace(events=(self_loop_event,) * horizon)).valid


def _goal_satisfied_within_one_event(spec: Spec) -> bool:
    """Whether some length-1 trace already satisfies the goal (Defect 6):
    PROTOCOL.md §6's non-vacuity guard reads "satisfied by any trace shorter
    than two **steps**" -- event count, not `shortest_goal_plan`'s non-idle
    *cost*. A two-event plan `[idle, goal-edge]` costs 1 non-idle action but
    has 2 events, so it must not be rejected; only a 1-event trace (0-event
    traces are forbidden entirely -- `validate_trace`) that already reaches
    the goal counts. `Reach.k >= 1` always holds (`validate.py`), so state
    index 1 is always inside the goal's window and checking one step from the
    initial state is sufficient."""
    fsm, goal = spec.fsm, spec.goal
    return any(
        goal.props <= fsm.labels.get(target, frozenset())
        for (state, _event), target in fsm.transitions.items()
        if state == fsm.initial
    )


@dataclass(frozen=True)
class TierWitness:
    """Everything the audit needs for one tier's witness (Defect 3): the old
    schema kept the events and the oracle index but silently dropped the
    exact feasible set `tier_witnesses_full` already computes, and never
    recorded which property slots the witness actually trips. `feasible` is
    the declared feasible step-index set (empty for `"pos"`, which has no
    violation to place); `target_property_id` is the oracle's own
    `verdict.violated` for this witness (`None` for `"pos"`);
    `violated_property_ids` is every slot `oracle.violated_property_ids`
    reports (can differ from `target_property_id` if a witness happens to
    trip more than one slot); `c2_eligible` is PROTOCOL.md §1.2's
    single-violation-instance flag, exactly one violated slot."""

    events: tuple[str, ...]
    index: int | None
    feasible: tuple[int, ...]
    target_property_id: str | None
    violated_property_ids: tuple[str, ...]
    c2_eligible: bool


def _tier_witness_records(
    spec: Spec, full: dict[str, tuple[tuple[str, ...], int | None, list[int]]]
) -> dict[str, TierWitness]:
    """`tier_witnesses_full`'s raw per-tier tuples, enriched with the
    oracle-derived fields Defect 3 requires: the target property id
    (`verdict.violated`, straight from the witness's own oracle check), every
    slot it violates, and the derived C2-eligibility flag."""
    records: dict[str, TierWitness] = {}
    for tier, (events, idx, feasible) in full.items():
        trace = Trace(events=events)
        verdict = check(spec, trace)
        violated = tuple(violated_property_ids(spec, trace))
        records[tier] = TierWitness(
            events=events,
            index=idx,
            feasible=tuple(feasible),
            target_property_id=verdict.violated,
            violated_property_ids=violated,
            c2_eligible=len(violated) == 1,
        )
    return records

"""Positive sampling and the three-tier negative generator (phase-1 design).

Everything here takes an explicit `random.Random` (or a `seed` at the dataset
level) -- same seed, same dataset.

**Sampling mechanism** (`sample_positive` and the corruption functions): guided
rejection sampling. A random legal walk of the FSM is *biased* -- via
per-step weights, never a hard constraint -- towards avoiding `Never`-forbidden
states and resolving `RespondWithin`/`NextImplies` obligations before their
deadline (for positives), or towards the opposite (for T2/T3 corruptions). The
walk is always legal (only events defined at the current state are ever
chosen); the bias only affects *which* legal event is picked. The oracle is
the actual proof: every generated trace is `check()`-ed before being accepted,
and a walk is retried (with a fresh random draw) if it does not land in the
intended verdict. This keeps the generator honest even though the bias
heuristics are family-specific approximations, not guarantees.

Every negative is validated against the oracle before being emitted (never
silently mislabelled); a generator that cannot satisfy its tier after
`max_attempts` raises `RuntimeError`. `build_dataset` catches that per-record
and counts it as a retry or, if exhausted, a drop -- both reported in
`DatasetStats` rather than silently swallowed.
"""

from __future__ import annotations

import itertools
import random
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from constrained_trace_ebm.fsm import (
    EVENTS,
    FSM,
    T_MAX,
    Spec,
    Trace,
    Verdict,
    arbiter,
    bounded_counter,
    derive_states,
    handshake,
)
from constrained_trace_ebm.oracle import all_transitions_legal, check
from constrained_trace_ebm.properties import Never, NextImplies, RespondWithin
from constrained_trace_ebm.search import min_hamming_repair

WeightFn = Callable[[int, str, int, int, dict], float]
UpdateFn = Callable[[dict, int, str, int, int], None]


# ---------------------------------------------------------------------------
# Generic biased walker, shared by positive sampling and all three corruptions.
# ---------------------------------------------------------------------------


def _walk(
    fsm: FSM,
    start: int,
    n_steps: int,
    rng: random.Random,
    weight_fn: WeightFn,
    update_ctx: UpdateFn,
    ctx: dict,
) -> list[str]:
    """A legal random walk of `n_steps` events, biased by `weight_fn`.

    `ctx` is mutable state threaded through `update_ctx` after each step, so
    the bias can depend on what has happened so far (e.g. an open
    `RespondWithin` obligation). Raises `RuntimeError` if some reachable state
    has no legal outgoing event -- a dead end for the requested walk length.

    Returns only the events. Picking the next step only ever needs the
    current state (a scalar, tracked in the loop below), never the full state
    history, so keeping a parallel states list here would just be a second,
    driftable implementation of `fsm.derive_states` -- callers derive states
    from the returned events when they need them.
    """
    events: list[str] = []
    state = start
    for i in range(n_steps):
        candidates = [e for e in EVENTS if (state, e) in fsm.transitions]
        if not candidates:
            raise RuntimeError(f"_walk: no legal event from state {state} at step {i}")
        weights = [weight_fn(state, e, fsm.transitions[(state, e)], i, ctx) for e in candidates]
        (event,) = rng.choices(candidates, weights=weights, k=1)
        target = fsm.transitions[(state, event)]
        update_ctx(ctx, state, event, target, i)
        state = target
        events.append(event)
    return events


def _never_forbidden_states(fsm: FSM, properties: tuple) -> set[int]:
    forbidden = set()
    for state in range(fsm.n_states):
        label = fsm.labels.get(state, frozenset())
        for prop in properties:
            if isinstance(prop, Never) and prop.props <= label:
                forbidden.add(state)
    return forbidden


def _next_implies_risky_edges(fsm: FSM, properties: tuple) -> set[tuple[int, str]]:
    risky = set()
    for (state, event), target in fsm.transitions.items():
        label = fsm.labels.get(target, frozenset())
        for prop in properties:
            if isinstance(prop, NextImplies) and prop.trigger == event and prop.required not in label:
                risky.add((state, event))
    return risky


def _safe_walk(spec: Spec, start: int, n_steps: int, rng: random.Random) -> list[str]:
    """A legal walk biased to satisfy every property in `spec` (best-effort, see
    module docstring -- callers must still validate with the oracle)."""
    fsm = spec.fsm
    forbidden = _never_forbidden_states(fsm, spec.properties)
    risky_next = _next_implies_risky_edges(fsm, spec.properties)
    respond_props = [p for p in spec.properties if isinstance(p, RespondWithin)]

    def weight_fn(state: int, event: str, target: int, i: int, ctx: dict) -> float:
        w = 1.0
        if target in forbidden:
            w *= 0.02
        if (state, event) in risky_next:
            w *= 0.02
        label_target = fsm.labels.get(target, frozenset())
        for deadline, prop in ctx["pending"]:
            if deadline - i <= 1:
                w *= 8.0 if prop.response in label_target else 0.1
        return w

    def update_ctx(ctx: dict, state: int, event: str, target: int, i: int) -> None:
        label_target = fsm.labels.get(target, frozenset())
        ctx["pending"] = [(d, p) for d, p in ctx["pending"] if p.response not in label_target]
        for prop in respond_props:
            if event == prop.trigger:
                ctx["pending"].append((i + prop.k, prop))

    return _walk(fsm, start, n_steps, rng, weight_fn, update_ctx, ctx={"pending": []})


def sample_positive(spec: Spec, length: int, rng: random.Random, max_attempts: int = 200) -> Trace:
    """Rejection-sample a legal trace of `length` steps satisfying every property.

    See the module docstring for the guided-sampling mechanism.
    """
    for _ in range(max_attempts):
        events = _safe_walk(spec, spec.fsm.initial, length, rng)
        candidate = Trace(events=tuple(events))
        if check(spec, candidate).valid:
            return candidate
    raise RuntimeError(f"sample_positive: no valid trace of length {length} found in {max_attempts} attempts")


# ---------------------------------------------------------------------------
# T1 -- exactly one event undefined from the state the original walk was in.
# ---------------------------------------------------------------------------


def corrupt_t1(spec: Spec, trace: Trace, rng: random.Random) -> tuple[Trace, int]:
    """Corrupt exactly one event of `trace` into one undefined from the state
    the original legal walk was in at that step. Returns `(trace, t)` where
    `t` is the corrupted step -- always equal to `Verdict.violation_index`.

    An illegal step is an event undefined from the current state, full stop.
    There is no re-simulated suffix and no "arbitrary but valid landing
    state": once the run hits the undefined event it is in the absorbing
    sink (`fsm.derive_states`) for the rest of the trace, by definition. The
    old re-simulated suffix implied the *states* after `t` could be repaired
    independently of the *events* after `t` -- exactly what event-only
    `Trace` semantics forbid (a trace's states are nothing but a derived
    cache of its events). So the corrupted trace is the original events with
    only position `t` replaced: event-level Hamming distance to the original
    is exactly 1, and the suffix is untouched.
    """
    fsm = spec.fsm
    states = derive_states(fsm, trace.events)
    indices = list(range(len(trace.events)))
    rng.shuffle(indices)

    for t in indices:
        illegal_events = [e for e in EVENTS if (states[t], e) not in fsm.transitions]
        if not illegal_events:
            continue
        rng.shuffle(illegal_events)
        for bad_event in illegal_events:
            new_events = trace.events[:t] + (bad_event,) + trace.events[t + 1 :]
            candidate = Trace(events=new_events)
            verdict = check(spec, candidate)
            if not verdict.valid and verdict.violated == "transition" and verdict.violation_index == t:
                return candidate, t
    raise RuntimeError("corrupt_t1: failed to construct a valid T1 negative")


# ---------------------------------------------------------------------------
# T2 -- all transitions legal, steered into a Never-violating state.
# ---------------------------------------------------------------------------


def _shortest_legal_path_to(fsm: FSM, start: int, targets: set[int]) -> list[tuple[int, str, int]] | None:
    """BFS over legal (state, event) edges for the shortest path from `start`
    into `targets`. Returns the edge list, or `None` if unreachable."""
    if start in targets:
        return []
    visited = {start}
    queue: deque[tuple[int, list[tuple[int, str, int]]]] = deque([(start, [])])
    while queue:
        state, path = queue.popleft()
        for event in EVENTS:
            target = fsm.transitions.get((state, event))
            if target is None or target in visited:
                continue
            new_path = path + [(state, event, target)]
            if target in targets:
                return new_path
            visited.add(target)
            queue.append((target, new_path))
    return None


def corrupt_t2(
    spec: Spec, trace: Trace, rng: random.Random, max_attempts: int = 50
) -> tuple[Trace, int]:
    """Steer a legal walk into a `Never`-forbidden state via the shortest legal
    path from the initial state, then pad legally to the original length.
    Returns `(trace, idx)` where `idx` is the step that entered the forbidden
    state (oracle.py's step index space) -- equal to `Verdict.violation_index`.
    """
    fsm = spec.fsm
    forbidden = _never_forbidden_states(fsm, spec.properties)
    if not forbidden:
        raise RuntimeError("corrupt_t2: spec has no Never property")

    path = _shortest_legal_path_to(fsm, fsm.initial, forbidden)
    if path is None:
        raise RuntimeError("corrupt_t2: no forbidden state reachable from the initial state")

    length = len(trace.events)
    if len(path) > length:
        raise RuntimeError("corrupt_t2: forbidden state unreachable within the requested trace length")

    prefix_events = tuple(event for _, event, _ in path)
    prefix_states = derive_states(fsm, prefix_events)  # path is all-legal edges -- never hits SINK
    # The forbidden state sits at prefix_states index len(path); imputed to the
    # step that entered it (oracle.py's single index-space convention), i.e.
    # the last edge of `path`.
    corrupted_index = max(0, len(path) - 1)
    remaining = length - len(prefix_events)

    for _ in range(max_attempts):
        try:
            tail_events = _safe_walk(spec, prefix_states[-1], remaining, rng) if remaining > 0 else []
        except RuntimeError:
            continue
        full_events = prefix_events + tuple(tail_events)
        candidate = Trace(events=full_events)
        verdict = check(spec, candidate)
        if (
            not verdict.valid
            and verdict.violated is not None
            and verdict.violated.startswith("never:")
            and verdict.violation_index == corrupted_index
        ):
            return candidate, corrupted_index
    raise RuntimeError("corrupt_t2: failed to construct a valid T2 negative")


# ---------------------------------------------------------------------------
# T3 -- all transitions legal, no forbidden state, RespondWithin violation
# only. The raison d'etre of the project: a 2-state local window cannot see
# a k>=4-step deadline.
# ---------------------------------------------------------------------------


def _steer_deadline(
    spec: Spec, prop: RespondWithin, rng: random.Random, n_steps: int, forbidden: set[int], resolve: bool
) -> tuple[list[str] | None, int | None]:
    """Walk `n_steps` steps, biased to fire `prop.trigger` early and then to
    *avoid* `prop.response`. One helper drives both the T3 negative and its
    matched twin (phase-1 design) -- a twin is the same stalling walk with a
    different stopping condition, not a new procedure:

    - `resolve=False` (T3 negative): avoid the response for the whole
      `k`-step window -- the deadline is missed.
    - `resolve=True` (T3 twin / matched positive): avoid the response for
      `k - 1` steps, then force it at the last possible step. Same trigger,
      same stalling pattern, but resolved with a one-step margin -- so the
      only reliable difference between the twins is the deadline arithmetic
      itself, not an artifact of how long the walk stalls.

    A subtlety this must guard against, scoped to the tracked stall window
    (`i < deadline`) only: some FSMs (e.g. arbiter) can legally fire
    `prop.trigger` again from a *different* state while still stalling (the
    oracle tracks every firing independently), which would open a second,
    untracked obligation and silently break the fire_index/margin guarantee
    this function promises -- so that is blocked *during the window*.
    Re-firing as a *self-loop* (e.g. bounded_counter's repeated `reset` in
    `draining`) is left alone even inside the window: the oracle resolves
    all pending obligations at once when the response finally holds, so a
    same-state refire only pushes a later, strictly more lenient deadline
    behind the one already tracked -- it is the intended stalling mechanism
    for families whose trigger doubles as their own "no progress" event, not
    a second independent obligation. Once past the window (`i >= deadline`,
    already decided one way or the other), the trigger is free to fire again
    for whatever mundane reason the rest of the walk needs it to.

    Returns `(events, fire_index)`, or `(None, None)` if the trigger never
    fired or the deadline/resolution point falls outside the requested
    length. Callers derive states from the events via `fsm.derive_states`
    when they need them (e.g. to inspect the margin state) -- `_walk` itself
    only ever needs the current state to pick the next step.
    """
    fsm = spec.fsm
    ctx = {"fired": False, "deadline": None}

    def weight_fn(state: int, event: str, target: int, i: int, ctx: dict) -> float:
        w = 1.0
        if target in forbidden:
            w *= 0.02
        if not ctx["fired"]:
            if event == prop.trigger:
                # Some FSMs let the trigger fire from a state that instantly resolves it
                # (e.g. arbiter's req0 from idle immediately grants) -- that is not a stall,
                # it is a trivial same-step resolution. Prefer firing into a state that does
                # NOT already satisfy the response, so there is an actual window to steer.
                already_resolved = prop.response in fsm.labels.get(target, frozenset())
                w *= 0.0 if already_resolved else 6.0  # never fire into a trivial same-step resolution
            return w

        deadline = ctx["deadline"]
        if i >= deadline:
            return w  # outcome already decided -- no special treatment needed anymore

        if event == prop.trigger and target != state:
            return 0.0  # a second, differently-located firing inside the window -- untracked obligation
        has_response = prop.response in fsm.labels.get(target, frozenset())
        # `target` becomes states[i + 1]; resolving at STATE index `deadline - 1` (one step
        # of margin before the deadline state) means forcing it at DECISION step `deadline - 2`.
        if resolve and i == deadline - 2:
            w *= 8.0 if has_response else 0.1  # force resolution at the one-step-margin state
        elif has_response:
            w *= 0.02  # steer away from an early (satisfying) response
        elif target != state:
            # Stay anchored in the stalling state (its self-loop is exactly the permissive
            # "no progress" edge each FSM was built with) instead of wandering to a state
            # that may have no path back to the response -- otherwise the forced step above
            # can find itself unable to resolve at all. This also makes negatives and twins
            # follow the same stalling pattern for longer, which is itself part of closing
            # the distributional gap the phase-1 design flags.
            w *= 0.05
        return w

    def update_ctx(ctx: dict, state: int, event: str, target: int, i: int) -> None:
        if not ctx["fired"] and event == prop.trigger:
            ctx["fired"] = True
            ctx["deadline"] = i + prop.k

    events = _walk(fsm, fsm.initial, n_steps, rng, weight_fn, update_ctx, ctx)
    if not ctx["fired"] or ctx["deadline"] is None:
        return None, None
    required_length = ctx["deadline"] - 1 if resolve else ctx["deadline"]
    if required_length > n_steps:
        return None, None
    fire_index = next(i for i, e in enumerate(events) if e == prop.trigger)
    return events, fire_index


def corrupt_t3(
    spec: Spec, trace: Trace, rng: random.Random, max_attempts: int = 50
) -> tuple[Trace, int]:
    """Steer a legal walk into missing a `RespondWithin` deadline, visiting no
    `Never`-forbidden state. Returns `(trace, idx)` where `idx` is the step
    that fired the trigger -- often *different* from `Verdict.violation_index`
    (the deadline step), by design: this is the localization subtlety
    the phase-1 design calls out.
    """
    respond_props = [p for p in spec.properties if isinstance(p, RespondWithin)]
    if not respond_props:
        raise RuntimeError("corrupt_t3: spec has no RespondWithin property")

    fsm = spec.fsm
    forbidden = _never_forbidden_states(fsm, spec.properties)
    length = len(trace.events)

    for _ in range(max_attempts):
        prop = rng.choice(respond_props)
        events, fire_index = _steer_deadline(spec, prop, rng, length, forbidden, resolve=False)
        if events is None:
            continue
        candidate = Trace(events=tuple(events))
        verdict = check(spec, candidate)
        states = derive_states(fsm, candidate.events)
        if (
            not verdict.valid
            and verdict.violated == prop.id()
            and all_transitions_legal(fsm, candidate)
            and all(s not in forbidden for s in states)
        ):
            return candidate, fire_index
    raise RuntimeError("corrupt_t3: failed to construct a valid T3 negative")


# ---------------------------------------------------------------------------
# Counterfactual pairing (PLAN.md "Data and ground truth", PROTOCOL.md §6.3):
# every T2/T3 negative's twin is built FROM it, by single-event repair --
# never sampled independently, which is what left the old
# `corrupt_t2_twin`/`corrupt_t3_twin` pair only distribution-matched (measured
# Hamming distance 7 on one pair, 1/24 pairs at distance 1).
# ---------------------------------------------------------------------------


def repair_twin(spec: Spec, trace: Trace, rng: random.Random) -> Trace | None:
    """The matched positive for a T2/T3 (and, via the caller, T1) negative:
    among every event-level Hamming-distance-1 edit of `trace` that the oracle
    accepts as valid, one chosen **uniformly at random**. `None` if that set is
    empty -- the negative is then rejected from the paired corpus, not
    silently paired with a more-distant twin (PLAN.md is explicit about this).

    `search.min_hamming_repair` is used only as a cheap pre-filter (skip
    enumerating when the true optimum exceeds 1); it is never used to *pick*
    the twin, because Dijkstra's deterministic tie-breaking would impose an
    undeclared prior over which of several equally-valid distance-1 repairs a
    given negative gets.

    The whole paired cohort built this way therefore has `d_opt = 1` by
    construction, and the honest description of a repair run drawn from it is
    "finding one-edit repairs while searching a radius-three ball"
    (PROTOCOL.md §6.3) -- never "repair within radius three".
    """
    optimum = min_hamming_repair(spec, trace.events)
    if optimum is None or optimum[1] != 1:
        return None  # pre-filter: no distance-1 repair exists (or trace.events was already valid)

    repairs: list[Trace] = []
    for i in range(len(trace.events)):
        for event in EVENTS:
            if event == trace.events[i]:
                continue
            candidate = Trace(events=trace.events[:i] + (event,) + trace.events[i + 1 :])
            if check(spec, candidate).valid:
                repairs.append(candidate)
    if not repairs:
        return None  # min_hamming_repair proved distance 1 exists; defensive, not expected to trigger
    return rng.choice(repairs)


# ---------------------------------------------------------------------------
# Leak diagnostics (phase-1 design): the steering procedures can leave a
# distributional fingerprint beyond the property violation itself. These are
# read-only measurements used by the CLI report, not part of the oracle.
# ---------------------------------------------------------------------------


def t2_near_miss_signature(spec: Spec, trace: Trace) -> bool:
    """True iff some state in `trace` has a legal outgoing edge into a
    Never-forbidden state -- the T2 steering signature: measured at
    100%/82%/42% (arbiter negatives/positives/bounded_counter positives) on
    2026-07-25, before matched twins closed the gap."""
    forbidden = _never_forbidden_states(spec.fsm, spec.properties)
    states = derive_states(spec.fsm, trace.events)
    return any(spec.fsm.transitions.get((s, e)) in forbidden for s in states for e in EVENTS)


def t3_trigger_stats(spec: Spec, trace: Trace) -> tuple[int, int]:
    """(trigger event count, longest consecutive run of the trigger event) in
    `trace.events`, for `spec`'s RespondWithin trigger -- the T3 steering
    signature: bounded_counter negatives averaged 9.15 (longest run 7) vs
    6.97 (run 3) for freely-sampled positives, measured on 2026-07-25."""
    trigger = next(p.trigger for p in spec.properties if isinstance(p, RespondWithin))
    count = sum(1 for e in trace.events if e == trigger)
    longest = current = 0
    for e in trace.events:
        current = current + 1 if e == trigger else 0
        longest = max(longest, current)
    return count, longest


# ---------------------------------------------------------------------------
# Dataset builder. Every family must support every tier (phase-1 design): a
# single `_generate_tier` helper stratifies each tier's records round-robin
# over the three families, instead of the four near-identical loops phase 1
# had (one of which used to filter families per tier -- no longer needed,
# since T2/T3 constructibility is now a structural property of every family,
# checked once upfront in `_spec_pool`).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Record:
    spec: Spec
    trace: Trace
    label: int  # 1 = valid/positive, 0 = negative
    tier: str  # "pos" | "t1" | "t2" | "t3"
    corrupted_index: int | None
    verdict: Verdict
    family: str  # "arbiter" | "handshake" | "bounded_counter"
    pair_id: int | None  # shared by the two members of a matched twin pair; None otherwise
    regime: str  # "easy" (freely-sampled positive) | "matched" (twin pair) | "unmatched" (T2/T3, no twin)
    target_property_id: str | None  # the pair's negative's verdict.violated; None for freely-sampled positives


@dataclass(frozen=True)
class DatasetStats:
    n_positive: int
    n_t1: int
    n_t2: int
    n_t3: int
    mean_length: float
    retries: dict = field(default_factory=dict)
    dropped: dict = field(default_factory=dict)
    unpairable: dict = field(default_factory=dict)  # tier -> count of negatives with no distance-1 repair
    t3_index_mismatch: int = 0
    cross_table: dict = field(default_factory=dict)  # (tier, family) -> count


FAMILIES: tuple[str, ...] = ("arbiter", "handshake", "bounded_counter")


def _assert_family_supports_all_tiers(family: str, spec: Spec) -> None:
    """Structural check, not a per-record retry: if a family cannot even in
    principle serve every tier, that is a bug in the FSM design, not a
    sampling fluke -- fail fast instead of silently starving one tier."""
    if not _never_forbidden_states(spec.fsm, spec.properties):
        raise RuntimeError(f"{family}: no legally-reachable Never violation -- T2 unconstructible")
    if not any(isinstance(p, RespondWithin) for p in spec.properties):
        raise RuntimeError(f"{family}: no RespondWithin property -- T3 unconstructible")


def _spec_pool() -> dict[str, list[Spec]]:
    pool = {
        "arbiter": [arbiter(n_clients=2)],  # n_clients=1 makes both properties vacuous, excluded here
        "handshake": [handshake(k=4), handshake(k=6)],
        "bounded_counter": [bounded_counter(n=5), bounded_counter(n=6)],
    }
    for family, specs in pool.items():
        for spec in specs:
            _assert_family_supports_all_tiers(family, spec)
    return pool


def _t3_length(spec: Spec, length: int) -> int:
    max_k = max(p.k for p in spec.properties if isinstance(p, RespondWithin))
    result = max(length, max_k + 3)
    assert result <= T_MAX, f"_t3_length: {result} exceeds T_MAX={T_MAX} (K_MAX bound assumed too small a margin)"
    return result


def _generate_tier(
    tier: str,
    n: int,
    pool: dict[str, list[Spec]],
    rng: random.Random,
    length: int,
    max_attempts_per_record: int,
    corrupt: Callable[[Spec, Trace, random.Random], tuple[Trace, int]] | None,
    is_intended_violation: Callable[[Verdict], bool],
    regime: str,
    pairing: str,  # "none" | "base" (T1: twin is the negative's own source trajectory) | "repair" (T2/T3)
    pair_ids: Iterator[int] | None = None,
) -> tuple[list[Record], int, int, int]:
    """Generate up to `n` records of `tier`, round-robin stratified over
    `FAMILIES`.

    `corrupt(spec, base_trace, rng) -> (trace, corrupted_index)`, or `None`
    for positives. `is_intended_violation(verdict)` decides whether a
    generated trace actually landed in the intended tier (never trusted
    blindly: every candidate is `check()`-ed regardless of what `corrupt` or
    the guided bias intended).

    `pairing="none"`: no twin, one record per accepted negative/positive.
    `pairing="base"` (T1 only): `corrupt_t1` changes exactly one event of
    `base`, so `base` itself -- already sampled, already known valid -- *is*
    the twin; no search needed. `pairing="repair"` (T2/T3): the twin is
    `repair_twin(spec, trace, rng)`, so it is a **function of the negative
    actually generated**, not an independent sample -- this is what gives the
    pair event-level Hamming distance exactly 1 (PLAN.md's coupling
    contract), unlike the old independently-sampled `*_twin` corruptions.
    When `repair_twin` finds no distance-1 repair, that attempt is retried
    (counted as `unpairable`, not `retries`) rather than emitting an unpaired
    negative -- a negative with no distance-1 repair is rejected from the
    paired corpus outright.

    Every paired record's `target_property_id` is the negative's
    `verdict.violated`, shared by both members of the pair, so the audit can
    check "same `target_property_id`" without dereferencing the twin.

    Returns `(records, retries, dropped, unpairable)`.
    """
    records: list[Record] = []
    retries = 0
    dropped = 0
    unpairable = 0
    for i in range(n):
        family = FAMILIES[i % len(FAMILIES)]
        spec = rng.choice(pool[family])
        record_length = _t3_length(spec, length) if tier == "t3" else length

        result = None
        for _ in range(max_attempts_per_record):
            try:
                base = sample_positive(spec, record_length, rng)
                trace, idx = (base, None) if corrupt is None else corrupt(spec, base, rng)
            except RuntimeError:
                retries += 1
                continue
            verdict = check(spec, trace)
            if not is_intended_violation(verdict):
                retries += 1
                continue

            if pairing == "none":
                result = (trace, idx, verdict, None)
                break
            if pairing == "base":
                result = (trace, idx, verdict, base)
                break
            # pairing == "repair"
            twin = repair_twin(spec, trace, rng)
            if twin is None:
                unpairable += 1
                continue
            result = (trace, idx, verdict, twin)
            break
        if result is None:
            dropped += 1
            continue

        trace, idx, verdict, twin = result
        label = 1 if corrupt is None else 0
        target = verdict.violated if label == 0 else None

        if pairing == "none":
            records.append(Record(spec, trace, label, tier, idx, verdict, family, None, regime, target))
            continue

        pair_id = next(pair_ids)
        twin_verdict = check(spec, twin)
        assert twin_verdict.valid, (tier, twin, twin_verdict)  # both pairing modes guarantee this by construction
        records.append(Record(spec, trace, 0, tier, idx, verdict, family, pair_id, regime, target))
        records.append(Record(spec, twin, 1, tier, None, twin_verdict, family, pair_id, regime, target))
    return records, retries, dropped, unpairable


def build_dataset(
    seed: int,
    n_per_tier: int = 25,
    length: int = 14,
    max_attempts_per_record: int = 30,
    matched_positives: bool = True,
) -> tuple[list[Record], DatasetStats]:
    """Build a dataset. Composition (PLAN.md "Data and ground truth"):

    - `3 * n_per_tier` freely-sampled positives, `regime="easy"`.
    - Up to `n_per_tier` T1 negatives, each paired with **its own original
      legal trajectory** (`corrupt_t1`'s `base`, unmodified) as its twin,
      `regime="matched"`. This is a change from phase 1b, where T1 got no
      twin at all: `corrupt_t1` was already a Hamming-distance-1 corruption
      of a legal base, so the base satisfies the coupling contract for free.
    - Up to `n_per_tier` T2 negatives and up to `n_per_tier` T3 negatives,
      each paired via `repair_twin` (`regime="matched"`) when
      `matched_positives=True`. A negative with no distance-1 repair is
      **rejected from the paired corpus**, so the realised T2/T3 counts can
      fall short of `n_per_tier` -- `DatasetStats.unpairable` reports how many
      were dropped for exactly this reason. With `matched_positives=False`,
      T2/T3 negatives are generated alone (`regime="unmatched"`), matching
      the phase-1b behaviour.

    Every paired tier contributes twice its negative count (one negative +
    one twin). Every tier is still stratified round-robin over the three
    families. Deterministic in `seed`.
    """
    rng = random.Random(seed)
    pool = _spec_pool()
    pair_ids = itertools.count()
    matched_regime = "matched" if matched_positives else "unmatched"

    tiers: list[tuple[str, int, Callable | None, Callable[[Verdict], bool], str, str]] = [
        ("pos", 3 * n_per_tier, None, lambda v: v.valid, "easy", "none"),
        (
            "t1",
            n_per_tier,
            corrupt_t1,
            lambda v: not v.valid and v.violated == "transition",
            "matched",
            "base",
        ),
        (
            "t2",
            n_per_tier,
            corrupt_t2,
            lambda v: not v.valid and (v.violated or "").startswith("never:"),
            matched_regime,
            "repair" if matched_positives else "none",
        ),
        # T3 = RespondWithin only (phase-1 design) -- a NextImplies violation would be
        # visible in a 2-state window and must never count as a T3 negative.
        (
            "t3",
            n_per_tier,
            corrupt_t3,
            lambda v: not v.valid and (v.violated or "").startswith("respond:"),
            matched_regime,
            "repair" if matched_positives else "none",
        ),
    ]

    records: list[Record] = []
    retries = {"pos": 0, "t1": 0, "t2": 0, "t3": 0}
    dropped = {"pos": 0, "t1": 0, "t2": 0, "t3": 0}
    unpairable = {"pos": 0, "t1": 0, "t2": 0, "t3": 0}
    for tier, n, corrupt, is_intended_violation, regime, pairing in tiers:
        tier_records, tier_retries, tier_dropped, tier_unpairable = _generate_tier(
            tier,
            n,
            pool,
            rng,
            length,
            max_attempts_per_record,
            corrupt,
            is_intended_violation,
            regime,
            pairing,
            pair_ids=pair_ids,
        )
        records.extend(tier_records)
        retries[tier] = tier_retries
        dropped[tier] = tier_dropped
        unpairable[tier] = tier_unpairable

    lengths = [len(r.trace.events) for r in records]
    cross_table: dict = {}
    for r in records:
        cross_table[(r.tier, r.family)] = cross_table.get((r.tier, r.family), 0) + 1
    # n_t1/n_t2/n_t3 and the mismatch count are about NEGATIVE records specifically
    # (twins are valid, so violation_index/corrupted_index comparison does not apply).
    t3_index_mismatch = sum(
        1 for r in records if r.tier == "t3" and r.label == 0 and r.verdict.violation_index != r.corrupted_index
    )

    stats = DatasetStats(
        n_positive=sum(1 for r in records if r.tier == "pos"),
        n_t1=sum(1 for r in records if r.tier == "t1" and r.label == 0),
        n_t2=sum(1 for r in records if r.tier == "t2" and r.label == 0),
        n_t3=sum(1 for r in records if r.tier == "t3" and r.label == 0),
        mean_length=(sum(lengths) / len(lengths)) if lengths else 0.0,
        retries=retries,
        dropped=dropped,
        unpairable=unpairable,
        t3_index_mismatch=t3_index_mismatch,
        cross_table=cross_table,
    )
    return records, stats

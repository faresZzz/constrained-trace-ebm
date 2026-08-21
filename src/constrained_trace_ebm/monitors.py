"""Monitor compilation: a spec's conjunction of properties becomes one deterministic
product monitor (PLAN.md Rock 1, PROTOCOL.md §1).

Each property class compiles to a small deterministic monitor over an opaque
finite state set. The conjunction compiles to a **product monitor** whose state
is the tuple of component states, with every rejecting tuple collapsed into a
single absorbing `REJECT`.

**Why a product, and not per-property monitors run side by side.** `soft.py`
propagates a *joint* law over (FSM state x monitor state) under a factorised
event distribution. Conjunctive satisfaction is **not** the product of
per-property probabilities -- the properties consume the same event choices, so
their satisfaction events are correlated. A single product monitor is what makes
the conjunction exact.

**What the compiled object is.** A dense integer table `delta[m][s][a]`, which is
what `soft.py` indexes. The FSM's rejecting sink is deliberately *not* a row of
this table: it lives on the FSM axis, where it is absorbing and unsatisfying, so
`SINK = -1` never becomes an index (PROTOCOL.md §1). For an event undefined from
`s`, the monitor is **frozen** (`delta[m][s][a] == m`): that mass has already
left for the sink and can never be satisfied, so where its monitor component
would have gone is irrelevant.

**Truncation convention, shared with `oracle.py`.** A monitor rejects only once a
deadline index is actually present in the trace. A trace ending with an
obligation still outstanding, or a goal not yet reached but still in time, is
*pending* -- accepted, since it may be a truncated prefix of a longer legal run.

**Monitor sizes.** `Never` and `NextImplies` are 2 states; `RespondWithin` is
`k + 1` (no obligation, or `1..k-1` steps remaining to the **oldest** outstanding
deadline, or dead); `Reach` is `k + 2` (done, `1..k` states left to examine, or
dead). Tracking only the oldest deadline is exact because a response resolves
*every* open obligation at once, so the oldest is always the binding one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from constrained_trace_ebm.fsm import EVENTS, M_MAX, Spec
from constrained_trace_ebm.properties import (
    Never,
    NextImplies,
    Property,
    Reach,
    RespondWithin,
)
from constrained_trace_ebm.validate import SpecTooLargeError, validate_spec

REJECT = 0
"""The single absorbing rejecting state of every product monitor."""

# Opaque component-monitor states. Strings rather than an enum: they are never
# indices, they print readably in a failing test, and there are five of them.
_DEAD = "dead"
_OK = "ok"
_NONE = "none"  # RespondWithin: no obligation outstanding
_DONE = "done"  # Reach: the goal has been reached

_StepFn = Callable[[object, str, frozenset[str]], object]


@dataclass(frozen=True)
class ProductMonitor:
    """`delta[m][s][a] -> m'`, with `a` indexing `fsm.EVENTS`.

    `initial` already accounts for the FSM's initial state -- a `Never` violated
    at state 0, or a goal satisfied there, is decided before any event.
    Acceptance is simply `m != REJECT`.
    """

    n_states: int
    initial: int
    delta: tuple[tuple[tuple[int, ...], ...], ...]

    def accepts(self, m: int) -> bool:
        return m != REJECT


def _compile_property(prop: Property, initial_labels: frozenset[str]) -> tuple[object, _StepFn]:
    """`(initial_state, step)` where `step(m, event, next_labels) -> m'`.

    `step` is given the event driving the transition and the labels of the state
    it lands in; no property class needs the labels of the state it leaves,
    because those were examined when the run arrived there (or at `initial` for
    state 0).
    """
    if isinstance(prop, Never):
        def never(m: object, event: str, next_labels: frozenset[str]) -> object:
            if m is _DEAD:
                return _DEAD
            return _DEAD if prop.props <= next_labels else _OK

        return (_DEAD if prop.props <= initial_labels else _OK), never

    if isinstance(prop, NextImplies):
        def next_implies(m: object, event: str, next_labels: frozenset[str]) -> object:
            if m is _DEAD:
                return _DEAD
            return _DEAD if event == prop.trigger and prop.required not in next_labels else _OK

        return _OK, next_implies

    if isinstance(prop, RespondWithin):
        def respond_within(m: object, event: str, next_labels: frozenset[str]) -> object:
            if m is _DEAD:
                return _DEAD
            # A trigger opens an obligation only when none is outstanding: the
            # monitor tracks the *oldest* deadline, and a later trigger never
            # precedes one already open.
            remaining = prop.k if (m is _NONE and event == prop.trigger) else m
            if remaining is _NONE:
                return _NONE
            remaining -= 1
            if prop.response in next_labels:
                return _NONE  # a response resolves every open obligation at once
            return _DEAD if remaining == 0 else remaining

        # Nothing can be outstanding before the first event, so the labels of
        # state 0 cannot resolve or breach anything.
        return _NONE, respond_within

    if isinstance(prop, Reach):
        def reach(m: object, event: str, next_labels: frozenset[str]) -> object:
            if m is _DEAD or m is _DONE:
                return m
            if prop.props <= next_labels:
                return _DONE
            remaining = m - 1
            return _DEAD if remaining == 0 else remaining

        return (_DONE if prop.props <= initial_labels else prop.k), reach

    raise TypeError(f"unknown property type: {type(prop)!r}")


def _spec_key(spec: Spec) -> tuple:
    """A hashable structural key. `Spec` holds dicts, so it is unhashable itself;
    this is only a cache key, never an identity (see `canonical.py` for that)."""
    fsm = spec.fsm
    return (
        fsm.n_states,
        fsm.initial,
        tuple(sorted(fsm.transitions.items())),
        tuple(sorted((s, tuple(sorted(labels))) for s, labels in fsm.labels.items())),
        tuple(prop.id() for prop in spec.properties),
        spec.goal.id() if spec.goal is not None else None,
    )


_CACHE: dict[tuple, ProductMonitor] = {}
_CACHE_LIMIT = 20_000


def assert_within_grammar(spec: Spec) -> None:
    """Enforce `M_MAX` (PROTOCOL.md §1: "at **every** L1 and L2 entry point").

    The other declared bounds do not imply it: the Cartesian product of three
    deadline-bounded slots can exceed 128 states, so only compilation can decide
    whether the reachable product fits. Without this check an out-of-grammar
    spec would quietly receive an L1 verdict.
    Compilation is memoised, so the check costs one dict lookup on the hot path.
    """
    compile_monitor(spec)


def compile_monitor(spec: Spec) -> ProductMonitor:
    """Compile `spec.properties` into one product monitor.

    Raises `SpecTooLargeError` if the product exceeds `M_MAX`. Such a spec is
    **outside the grammar this project handles** and is rejected rather than
    truncated (PROTOCOL.md §1) -- truncating would silently change what the spec
    means.
    """
    validate_spec(spec)
    key = _spec_key(spec)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    fsm = spec.fsm
    initial_labels = fsm.labels.get(fsm.initial, frozenset())
    compiled = [_compile_property(prop, initial_labels) for prop in spec.properties]
    steps = tuple(step for _, step in compiled)

    ids: dict[tuple[object, ...], int] = {}
    order: list[tuple[object, ...]] = []

    def intern(components: tuple[object, ...]) -> int:
        if any(c is _DEAD for c in components):
            return REJECT  # one dead component makes the whole conjunction dead
        if components not in ids:
            ids[components] = len(order) + 1  # REJECT owns 0
            order.append(components)
            if len(order) + 1 > M_MAX:
                raise SpecTooLargeError(
                    f"product monitor exceeds M_MAX={M_MAX} for spec properties "
                    f"{[p.id() for p in spec.properties]}"
                )
        return ids[components]

    def successor(components: tuple[object, ...], state: int, event: str) -> tuple[object, ...] | None:
        """`None` when `event` is undefined from `state` -- that mass goes to the
        FSM sink and the monitor is frozen."""
        target = fsm.transitions.get((state, event))
        if target is None:
            return None
        labels = fsm.labels.get(target, frozenset())
        return tuple(step(c, event, labels) for c, step in zip(components, steps))

    initial = intern(tuple(init for init, _ in compiled))

    # Closure over *all* (state, event) pairs rather than only jointly reachable
    # ones: it is closed by construction, costs nothing at this scale, and
    # removes any chance of `delta` naming a state the table does not contain.
    queue = list(order)
    while queue:
        components = queue.pop()
        for state in range(fsm.n_states):
            for event in EVENTS:
                nxt = successor(components, state, event)
                if nxt is None:
                    continue
                before = len(order)
                intern(nxt)
                if len(order) > before:
                    queue.append(nxt)

    n_states = len(order) + 1
    delta: list[tuple[tuple[int, ...], ...]] = [
        tuple(tuple(REJECT for _ in EVENTS) for _ in range(fsm.n_states))  # REJECT is absorbing
    ]
    for m_id, components in enumerate(order, start=1):
        rows = []
        for state in range(fsm.n_states):
            row = []
            for event in EVENTS:
                nxt = successor(components, state, event)
                row.append(m_id if nxt is None else intern(nxt))
            rows.append(tuple(row))
        delta.append(tuple(rows))

    assert len(order) + 1 == n_states, "monitor closure was incomplete"
    monitor = ProductMonitor(n_states=n_states, initial=initial, delta=tuple(delta))
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()  # generation sweeps millions of candidates; bound the memo
    _CACHE[key] = monitor
    return monitor

"""Core data model and the three parameterized FSM families (phase-1 design).

Global, fixed vocabularies (`EVENTS`, `ATOMIC_PROPS`, `MAX_STATES`) are shared by
every family so a spec can later be encoded into a fixed-size tensor (phase 2).

**Load-bearing invariant**: every family's FSM is *permissive* (its raw transition
table allows reaching a state that violates a property) while the *properties*
are what forbid it. If no legal trace could ever violate a property, tiers T2/T3
in `traces.py` would be unconstructible. `tests/test_fsm.py` asserts this for
every family.

**Tier-vs-family invariant (phase 1b)**: every family carries
*both* a `Never` whose violating state is legally reachable *and* a
`RespondWithin` that is legally violable (a legal path exists where the
response is absent for >= k steps). Without this, a corruption tier would be
confounded with a single family (e.g. T3 <=> handshake only), and a claim like
"global scoring beats the local baseline on T3" would really be a claim about
one 3-state FSM. `NextImplies` is kept in the property language only as a
*distractor* that positives must also satisfy -- it is deliberately not
attached to any of the three families here (YAGNI: it adds no family-specific
value yet and a NextImplies violation is visible in a 2-state window anyway,
so attaching it would risk it leaking into what should be a pure T3 tier);
it is still exercised directly by the oracle's gold tests.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from constrained_trace_ebm.properties import (  # NextImplies intentionally unused, see module docstring
    Never,
    Property,
    Reach,
    RespondWithin,
)

# Declared numeric bounds (PROTOCOL.md §1). Single source of truth: every other
# module imports them from here rather than restating a literal.
MAX_STATES = 10
T_MAX = 30  # horizon
P_MIN = 1  # properties per spec, minimum: a spec with none is trivially satisfied
P_MAX = 3  # properties per spec
K_MAX = 12  # deadline accepted by the judge (jalon 1: raised from 10 so 11 and 12 can be held out)
# Corpus v2 deadlines and M1's k / 10 input stay at 10: frozen when K_MAX rose to 12
# (docs/jalon1/PROTOCOLE_JALON_1_2026-11-16.md, « Les données »).
K_MAX_V2 = 10
M_MAX = 128  # compiled product-monitor states
SINK = -1  # rejecting sink sentinel -- never a tensor index (PROTOCOL.md §1)

EVENTS: tuple[str, ...] = ("req0", "req1", "rel0", "rel1", "tick", "reset")
ATOMIC_PROPS: tuple[str, ...] = ("grant0", "grant1", "idle", "busy", "full", "error")


@dataclass(frozen=True)
class FSM:
    """A partial, deterministic finite-state machine.

    `transitions` is intentionally partial: an event undefined from a given
    state is illegal there (see `oracle.check`).
    """

    n_states: int
    transitions: dict[tuple[int, str], int]
    initial: int
    labels: dict[int, frozenset[str]]


@dataclass(frozen=True)
class Spec:
    """`properties` are the **safety constraints**; `goal` is the separate
    `goal`-flagged slot (PLAN.md, "Goals: planning, not only verification").

    They are separate fields because the two tasks ask different questions.
    Verification (C1-C3) asks whether a trace breaches a constraint, and a goal
    folded into that conjunction would make every trace that merely fails to
    reach the goal "invalid" -- changing what the tiers mean. Planning (C6) asks
    for both at once, which is what `planning_spec()` returns. PROTOCOL.md §6
    words C6's success the same way: goal reached **and** no constraint violated.

    Since `planning_spec()` puts the goal in a property slot, a spec carrying a
    goal may hold at most `P_MAX - 1` constraints.
    """

    fsm: FSM
    properties: tuple[Property, ...]
    goal: Reach | None = None

    def planning_spec(self) -> Spec:
        """The conjunction the planning task checks: constraints **and** goal."""
        if self.goal is None:
            raise ValueError("spec carries no goal; planning is undefined for it")
        return Spec(fsm=self.fsm, properties=self.properties + (self.goal,))


@dataclass(frozen=True)
class Trace:
    """**Event-only**: a trace *is* its sequence of events (PLAN.md, "Trace semantics").

    `states` is an *optional derived cache*, kept for readability and figures. It
    is never a factor in the semantic verdict: `oracle.check` derives states
    itself, so identical event sequences always receive identical verdicts. When
    present, the cache must equal `derive_states(fsm, events)` exactly; a
    disagreement is a **representation error** raised by
    `validate.validate_trace`, not a transition violation.
    """

    events: tuple[str, ...]
    states: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Verdict:
    valid: bool
    violation_index: int | None
    violated: str | None


def derive_states(fsm: FSM, events: Sequence[str]) -> tuple[int, ...]:
    """The **single** state-derivation path in the project (PROTOCOL.md §1).

    Returns `len(events) + 1` states starting at `fsm.initial`. An event
    undefined from the current state sends the run to the **absorbing rejecting
    sink** `SINK`: since no `(SINK, event)` key exists in a transition table,
    the run stays there for the rest of the trace with no special case. There is
    no legally re-simulated suffix.

    Two implementations of this would drift, and the drift would stay invisible
    until it changed a verdict -- oracle, generators, CLI, encoders and figures
    all route through here.
    """
    state = fsm.initial
    states = [state]
    for event in events:
        target = fsm.transitions.get((state, event))
        state = SINK if target is None else target
        states.append(state)
    return tuple(states)


def first_undefined_index(states: Sequence[int]) -> int | None:
    """The step index of the first undefined event in a derived state sequence,
    or `None` if every event was defined. `states[i] == SINK` means the event at
    step `i - 1` was undefined, so the step index is one less."""
    for i, state in enumerate(states):
        if state == SINK:
            return i - 1
    return None


# ---------------------------------------------------------------------------
# Family: arbiter -- mutual exclusion over up to 2 clients.
# ---------------------------------------------------------------------------


def arbiter(n_clients: int = 2, k: int = 4) -> Spec:
    """Mutual-exclusion arbiter over `n_clients` clients (1 or 2), carrying two
    properties: `Never({"grant0", "grant1"})` (mutual exclusion) and
    `RespondWithin("req0", "grant0", k)` (fairness/starvation: client 0 must
    not be kept waiting forever while client 1 keeps holding the grant).

    States: 0=idle, 1=grant0, 2=grant1, 3=both (mutex violation),
    4=pending0 (client 0 requested while client 1 holds the grant -- not yet
    granted). The FSM is deliberately permissive on both axes:
    - from state 1 (grant0 held), event `req1` legally transitions to state 3
      -- the raw transition table does not enforce mutual exclusion, `Never`
      is what forbids state 3;
    - from state 4 (pending0), event `tick` legally self-loops forever,
      starving client 0's request without ever granting it -- `RespondWithin`
      is what forbids that.

    `n_clients=1` disables the second client's request/release edges, making
    states 2, 3 and 4 all unreachable: nothing leads into state 2 (grant1)
    either, since the only edge into it is `req1`, which exists only when
    `n_clients == 2`. Only 2 of the 5 declared states are then reachable --
    `identity.reachable_states` returns `{0, 1}` and `identity.minimal_state_count`
    is 2. (Used purely for dataset variety in
    `sample_spec`; its properties are then vacuously satisfiable, so it must
    not be used to generate T2/T3 negatives -- `traces.build_dataset` never
    includes it in its per-tier pool.)
    """
    if n_clients not in (1, 2):
        raise ValueError("arbiter: n_clients must be 1 or 2")
    if k < 1:
        raise ValueError("arbiter: k must be >= 1")

    labels: dict[int, frozenset[str]] = {
        0: frozenset({"idle"}),
        1: frozenset({"grant0", "busy"}),
        2: frozenset({"grant1", "busy"}),
        3: frozenset({"grant0", "grant1", "busy"}),
        4: frozenset({"busy"}),
    }
    transitions: dict[tuple[int, str], int] = {
        (0, "tick"): 0,
        (0, "reset"): 0,
        (0, "req0"): 1,
        (1, "tick"): 1,
        (1, "reset"): 0,
        (1, "rel0"): 0,
        (2, "tick"): 2,
        (2, "reset"): 0,
        (2, "rel1"): 0,
        (3, "tick"): 3,
        (3, "reset"): 0,
        (3, "rel0"): 2,
        (3, "rel1"): 1,
        (4, "tick"): 4,  # permissive: legally starves client 0's pending request
        (4, "reset"): 0,
    }
    if n_clients == 2:
        transitions[(0, "req1")] = 2
        transitions[(1, "req1")] = 3  # permissive: overlapping grant, forbidden by Never
        transitions[(2, "req0")] = 4  # client 0 must wait for client 1 to release
        transitions[(4, "rel1")] = 1  # client 1 releases -> client 0 finally granted

    fsm = FSM(n_states=5, transitions=transitions, initial=0, labels=labels)
    return Spec(
        fsm=fsm,
        properties=(
            Never(frozenset({"grant0", "grant1"})),
            RespondWithin("req0", "grant0", k=k),
        ),
    )


# ---------------------------------------------------------------------------
# Family: handshake -- request/response under a deadline.
# ---------------------------------------------------------------------------


def handshake(k: int = 4) -> Spec:
    """`RespondWithin("req0", "grant0", k)` plus `Never({"error"})` over a
    4-state request/response FSM.

    States: 0=idle, 1=waiting (request pending), 2=granted, 3=error. From
    `waiting`, event `tick` legally loops forever without ever answering the
    request -- the permissive path a T3 negative steers into. Event `rel0`
    (reused here to mean "the response arrives") legally answers it. A second
    `req0` while already waiting is a protocol violation the FSM permissively
    allows into the `error` state (a double-request bug) -- `Never` is what
    forbids it.
    """
    if k < 1:
        raise ValueError("handshake: k must be >= 1")

    labels = {
        0: frozenset({"idle"}),
        1: frozenset({"busy"}),
        2: frozenset({"grant0", "busy"}),
        3: frozenset({"error"}),
    }
    transitions: dict[tuple[int, str], int] = {
        (0, "tick"): 0,
        (0, "reset"): 0,
        (0, "req0"): 1,
        (1, "tick"): 1,  # legal path where the response never arrives
        (1, "reset"): 0,
        (1, "rel0"): 2,
        (1, "req0"): 3,  # permissive: double request while waiting, forbidden by Never
        (2, "tick"): 0,
        (2, "reset"): 0,
        (3, "tick"): 3,
        (3, "reset"): 0,
    }
    fsm = FSM(n_states=4, transitions=transitions, initial=0, labels=labels)
    return Spec(
        fsm=fsm,
        properties=(RespondWithin("req0", "grant0", k), Never(frozenset({"error"}))),
    )


# ---------------------------------------------------------------------------
# Family: bounded_counter -- tick increments, error state past the maximum.
# ---------------------------------------------------------------------------


def bounded_counter(n: int = 5, k: int = 4) -> Spec:
    """Counter with states 0..n-1, an `error` overflow state `n`, and a single
    `draining` state `n+1`, carrying `Never({"error"})` and
    `RespondWithin("reset", "idle", k)`.

    `tick` increments the count; from the last valid count (`n - 1`), `tick`
    legally overflows into the `error` state instead of saturating or
    wrapping -- the FSM is permissive, `Never({"error"})` is what forbids it.

    `reset` does not jump straight to 0: it starts draining (from any
    counting or error state) into the dedicated `draining` state. From
    `draining`, `tick` completes the drain down to idle (state 0) -- the
    `reset` obligation is answered -- but `reset` legally self-loops in
    `draining` instead (someone keeps hitting reset before the drain
    finishes), which is the permissive path a T3 negative steers into:
    `RespondWithin("reset", "idle", k)` forbids draining taking more than
    `k` steps.
    """
    if n < 2:
        raise ValueError("bounded_counter: n must be >= 2")
    if k < 1:
        raise ValueError("bounded_counter: k must be >= 1")
    if n + 2 > MAX_STATES:
        raise ValueError(f"bounded_counter: n + 2 must be <= {MAX_STATES}")

    error = n
    draining = n + 1

    labels: dict[int, frozenset[str]] = {0: frozenset({"idle"})}
    for s in range(1, n - 1):
        labels[s] = frozenset({"busy"})
    labels[n - 1] = frozenset({"full", "busy"})
    labels[error] = frozenset({"error"})
    labels[draining] = frozenset({"busy"})

    transitions: dict[tuple[int, str], int] = {}
    for s in range(n - 1):
        transitions[(s, "tick")] = s + 1
        transitions[(s, "reset")] = draining
    transitions[(n - 1, "tick")] = error  # overflow into the forbidden error state
    transitions[(n - 1, "reset")] = draining
    transitions[(error, "tick")] = error
    transitions[(error, "reset")] = draining
    transitions[(draining, "tick")] = 0  # drain completes -> idle, answers the obligation
    transitions[(draining, "reset")] = draining  # permissive: restarts the drain, starves it

    fsm = FSM(n_states=n + 2, transitions=transitions, initial=0, labels=labels)
    return Spec(
        fsm=fsm,
        properties=(Never(frozenset({"error"})), RespondWithin("reset", "idle", k)),
    )


# ---------------------------------------------------------------------------
# Sampling a spec from the families, for dataset variety / unseen-specs splits.
# ---------------------------------------------------------------------------


def sample_spec(rng: random.Random) -> Spec:
    """Sample a random `Spec` across the three families with varied parameters.

    Used to build the "seen" vs "unseen" spec pools for later phases: hold out
    specific parameter values (e.g. a given `k` or `n`) from training to form
    the unseen-specs split.
    """
    family = rng.choice(("arbiter", "handshake", "counter"))
    if family == "arbiter":
        return arbiter(n_clients=rng.choice((1, 2)), k=rng.choice((4, 5, 6)))
    if family == "handshake":
        # k stays within K_MAX (see PROTOCOL.md §1): the compiled RespondWithin
        # monitor is linear in k, and the product-monitor bound depends on it.
        return handshake(k=rng.choice((4, 5, 6)))
    return bounded_counter(n=rng.choice((4, 5, 6)), k=rng.choice((4, 5, 6)))

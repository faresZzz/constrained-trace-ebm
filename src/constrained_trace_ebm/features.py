"""L3's input encoding (Rock 3, step R3.1a; `PROTOCOL.md` §2, §4.1).

**The dominating rule (R4): no monitor quantity ever reaches L3.** Not the
monitor state, not the survival probability, not any satisfaction-conditioned
state marginal. Exposing any of those would hand L3 the very computation it is
claimed to induce, and would invalidate the C1-int intervention (§4.1): a
ranking flip could then come from a leaked verdict instead of from the model
actually weighing the property encoding. Concretely, that rule is enforced
here as an **import boundary**, not just a convention: this module never
imports `monitors`, `dataset`, `census`, `oracle`, or `identity` --
`tests/test_features.py` parses this file's own AST to check that, the same
way `tests/test_optim.py` already does for `optim.py`.

L3 receives exactly three channels, and this module produces each of them:

1. **Events** (`encode_events`) -- a hard one-hot per-step encoding of a
   concrete trace. A *soft* per-step event distribution is not manufactured
   here: it is whatever upstream logits produce (e.g. via softmax), and is
   consumed directly as the `event_dist` argument to `state_marginal` below.
2. **The state marginal** (`state_marginal`, `hard_state_marginal`) -- the
   *unconditional, dynamics-only* distribution over `fsm`'s states, propagated
   by the FSM's own transition law alone. There is no monitor in this
   propagation at all: not a joint (FSM x monitor) law like `soft.py`'s exact
   L2 objective, just the FSM marginal by itself. `STATE_SLOTS = MAX_STATES +
   1` (config.py): ten padded real-state slots, plus one dedicated **sink**
   row carrying the mass of every event that was undefined where it was taken.
   That mass is never renormalised away -- an undefined event is absorbed,
   not forgiven -- which is exactly `soft.py`'s completed-transition-function
   convention, minus the monitor half of its joint state.
3. **The raw specification** (`encode_spec`) -- the transition tensor and
   label matrix (both dynamics, no monitor) plus a bounded, order-canonical
   encoding of the property *text itself* (which propositions, which events,
   which deadlines) -- never the compiled monitor `monitors.compile_monitor`
   would produce from it, and never a verdict `oracle.check` would compute
   from a trace against it.

**Vertex agreement is a design commitment, not a coincidence.** `state_marginal`
propagates via a completed transition *tensor* (`_transition_tensor`, shared
with `encode_spec`) using only exact 0.0/1.0 entries. When `event_dist` is
itself one-hot and the marginal starts one-hot (it always does, at
`fsm.initial`), every product and sum the propagation performs is between
exact 0.0s and 1.0s -- there is no float accumulation for `torch.equal` to be
lucky about, so `state_marginal` and `hard_state_marginal` must agree bit for
bit on a hard trace, by construction. `tests/test_features.py` checks this
with `torch.equal`, not a tolerance.

**A vocabulary trap, resolved once here rather than risked at every call
site.** `RespondWithin(trigger, response, k)` mixes two different
vocabularies that happen to share cardinality (6): `validate.py` checks
`trigger` against `EVENTS` and `response` against `ATOMIC_PROPS` (confirmed
again in `oracle.py`'s violation search, which compares `trigger` to
`events[t]` and `response` to a state's label set). Swapping them in an
encoder would not even change a tensor's shape, only its meaning, so
`_encode_property_slot` documents and hard-codes the assignment once instead
of leaving it to be silently reinvented per call site.

**Property-slot order is canonical, not construction order.** Slots are
filled by sorting `spec.properties` on the property's own `.id()` string,
so two isomorphic constructions of "the same" spec (properties built in a
different order, or reloaded from the corpus, which itself stores
`property_ids` pre-sorted -- see `dataset.py`) encode identically. Because
every `Never`/`Reach`/`RespondWithin` id is prefixed by its type name, this
sort is *first* a sort by type (`"never:" < "reach:" < "respond:"`,
lexicographically, for any parameters) and only *then* by content -- which is
exactly what makes the C1-int invariant checkable: `spec_a` and `spec_b`
share every slot except their single `Never`, and that slot lands at the same
index in both because the type ordering never depends on the conjunction
inside it. `spec.goal`, when present, always occupies its own final slot,
flagged by a `role` feature rather than folded into the sorted constraint
list -- it is a `Reach` like any goal-eligible constraint could be, but its
*role* (goal vs constraint), not its type, is what a slot must communicate.

**`NextImplies` is deliberately not silently absorbed.** It is one of the
four `Property` subclasses (`properties.py`) but "does not occur this cycle"
(`fsm.py`'s module docstring: kept only as an oracle-side distractor, never
attached to a family). `_encode_property_slot` gives it an explicit,
named branch in the type dispatch -- so it can never fall through to the
generic "unknown property type" case -- whose only behaviour is to `raise
NotImplementedError`. The one-hot property-type vocabulary itself stays at
the four categories the spec calls for (`never`/`respond_within`/`reach`/
`empty`); a fifth, permanently-dead "next_implies" dimension was considered
and rejected as the same kind of unrequested flexibility `fsm.py` itself
declines for the same property (its own words: "adds no family-specific
value yet").

**Not here, deliberately**: batching/padding multiple traces into one
tensor (no training loop exists yet to need it -- `encode_events` returns an
unpadded `[T, N_EVENTS]`, and a caller that needs a fixed-length batch owns
the pad-plus-mask wrapper when that caller exists); anything computed *from*
a trace against a spec (satisfaction, violation index, witness) -- that is
L1/L2 territory, exactly what R4 forbids handing to L3 pre-computed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from constrained_trace_ebm.config import N_EVENTS, PROPERTY_SLOTS, STATE_SLOTS
from constrained_trace_ebm.fsm import (
    ATOMIC_PROPS,
    EVENTS,
    FSM,
    K_MAX_V2,
    MAX_STATES,
    SINK,
    T_MAX,
    Spec,
    derive_states,
)
from constrained_trace_ebm.properties import (
    Never,
    NextImplies,
    Property,
    Reach,
    RespondWithin,
)
from constrained_trace_ebm.validate import ValidationError, validate_fsm, validate_spec

# Row MAX_STATES (index 10) of every STATE_SLOTS-wide tensor: the dedicated,
# absorbing sink. SINK itself (-1, fsm.py) must never be used as a tensor
# index -- every place below that would otherwise index by `state` checks
# `state == SINK` first and substitutes this named row instead.
SINK_ROW = MAX_STATES

N_ATOMIC_PROPS = len(ATOMIC_PROPS)  # config.py has no constant for this vocabulary; add it, don't guess N_EVENTS

_EVENT_INDEX = {event: i for i, event in enumerate(EVENTS)}
_PROP_INDEX = {prop: i for i, prop in enumerate(ATOMIC_PROPS)}

# Property-slot type vocabulary (PROTOCOL.md §2 item 3). NextImplies is
# deliberately absent -- see module docstring -- so encoding one raises
# instead of silently taking the "empty" or some other category.
_PROPERTY_TYPES: tuple[str, ...] = ("never", "respond_within", "reach", "empty")
_TYPE_INDEX = {name: i for i, name in enumerate(_PROPERTY_TYPES)}

# Per-slot feature layout, fixed offsets into a `PROPERTY_SLOT_DIM`-wide row:
# [ type one-hot (4) | role (1) | props multi-hot (6) | trigger one-hot (6) |
#   response one-hot (6) | k / K_MAX_V2 (1) ]   (k / 10, frozen; k may reach 12)
_TYPE_OFFSET = 0
_ROLE_OFFSET = _TYPE_OFFSET + len(_PROPERTY_TYPES)
_PROPS_OFFSET = _ROLE_OFFSET + 1
_TRIGGER_OFFSET = _PROPS_OFFSET + N_ATOMIC_PROPS
_RESPONSE_OFFSET = _TRIGGER_OFFSET + N_EVENTS
_K_OFFSET = _RESPONSE_OFFSET + N_ATOMIC_PROPS
PROPERTY_SLOT_DIM = _K_OFFSET + 1

_ROLE_CONSTRAINT = 0.0
_ROLE_GOAL = 1.0


@dataclass(frozen=True)
class SpecFeatures:
    """The raw-specification channel of L3's input (`PROTOCOL.md` §2 item 3).

    `transitions`: binary `[STATE_SLOTS, N_EVENTS, STATE_SLOTS]`. Row
    `s < fsm.n_states` has exactly one `1` per event -- its target, or the
    sink row if that event is undefined at `s`. The sink row (`SINK_ROW`) is
    absorbing: every event maps it to itself. Rows `fsm.n_states ..
    MAX_STATES - 1` are **padding for states that do not exist** in this FSM
    and are left entirely zero (no outgoing edge, real or sink-routed) --
    inventing a self-loop for a nonexistent state would be inventing
    dynamics, not padding shape.

    `labels`: binary `[STATE_SLOTS, N_ATOMIC_PROPS]`. Sink and padded rows
    are all-zero: the sink is rejected mass, not a state of the FSM, and a
    padded row is not a state either.

    `properties`: `[PROPERTY_SLOTS, PROPERTY_SLOT_DIM]`, float64. See the
    module docstring for the per-slot layout and the canonical slot order.

    `slot_mask`: `[PROPERTY_SLOTS]`, `1.0` for a slot that holds a real
    property (constraint or goal), `0.0` for an unused, padded slot. Padded
    slots still carry the "empty" type bit in `properties` (see
    `encode_spec`), so a consumer that forgets to apply the mask sees an
    explicit "nothing here" category rather than an ambiguous all-zero row.
    """

    transitions: torch.Tensor
    labels: torch.Tensor
    properties: torch.Tensor
    slot_mask: torch.Tensor


def _transition_tensor(fsm: FSM) -> torch.Tensor:
    """Binary `[STATE_SLOTS, N_EVENTS, STATE_SLOTS]` transition tensor,
    completed with an absorbing sink. See `SpecFeatures`'s docstring for what
    every row means; caller must have already validated `fsm`."""
    trans = torch.zeros((STATE_SLOTS, N_EVENTS, STATE_SLOTS), dtype=torch.float64)
    for s in range(fsm.n_states):
        for a, event in enumerate(EVENTS):
            target = fsm.transitions.get((s, event))
            row = SINK_ROW if target is None else target
            trans[s, a, row] = 1.0
    for a in range(N_EVENTS):
        trans[SINK_ROW, a, SINK_ROW] = 1.0  # sink absorbs every event
    return trans


def _label_tensor(fsm: FSM) -> torch.Tensor:
    """Binary `[STATE_SLOTS, N_ATOMIC_PROPS]` state-labelling matrix. Caller
    must have already validated `fsm`."""
    labels = torch.zeros((STATE_SLOTS, N_ATOMIC_PROPS), dtype=torch.float64)
    for s in range(fsm.n_states):
        for prop in fsm.labels.get(s, frozenset()):
            labels[s, _PROP_INDEX[prop]] = 1.0
    return labels


def _encode_property_slot(prop: Property, *, is_goal: bool) -> torch.Tensor:
    """One `[PROPERTY_SLOT_DIM]` feature vector for `prop`. See the module
    docstring for the `RespondWithin` trigger/response vocabulary split and
    for why `NextImplies` raises instead of falling through."""
    vec = torch.zeros(PROPERTY_SLOT_DIM, dtype=torch.float64)
    vec[_ROLE_OFFSET] = _ROLE_GOAL if is_goal else _ROLE_CONSTRAINT

    if isinstance(prop, Never):
        vec[_TYPE_OFFSET + _TYPE_INDEX["never"]] = 1.0
        for p in prop.props:
            vec[_PROPS_OFFSET + _PROP_INDEX[p]] = 1.0
    elif isinstance(prop, Reach):
        vec[_TYPE_OFFSET + _TYPE_INDEX["reach"]] = 1.0
        for p in prop.props:
            vec[_PROPS_OFFSET + _PROP_INDEX[p]] = 1.0
        vec[_K_OFFSET] = prop.k / K_MAX_V2
    elif isinstance(prop, RespondWithin):
        # trigger is an EVENT, response is an ATOMIC PROPOSITION -- see
        # module docstring; validate.py checks them against exactly these
        # two vocabularies, in this order.
        vec[_TYPE_OFFSET + _TYPE_INDEX["respond_within"]] = 1.0
        vec[_TRIGGER_OFFSET + _EVENT_INDEX[prop.trigger]] = 1.0
        vec[_RESPONSE_OFFSET + _PROP_INDEX[prop.response]] = 1.0
        vec[_K_OFFSET] = prop.k / K_MAX_V2
    elif isinstance(prop, NextImplies):
        raise NotImplementedError(
            "encode_spec: NextImplies has no property-slot encoding this cycle "
            "(fsm.py module docstring: it is kept only as an oracle-side "
            "distractor and is never attached to a family). Silently dropping "
            "or misencoding it would be worse than failing here."
        )
    else:
        raise ValidationError(f"encode_spec: unknown property type {type(prop)!r}")

    return vec


def encode_spec(spec: Spec) -> SpecFeatures:
    """The raw-specification channel (`PROTOCOL.md` §2 item 3). Bounds (R5)
    are enforced by `validate_spec` (which validates `spec.fsm` itself as its
    first step) before anything is built; a violation raises `ValidationError`
    naming the bound, nothing is truncated. See `SpecFeatures` and the module
    docstring for the encoding itself and the canonical slot order.
    """
    validate_spec(spec)  # validates spec.fsm too -- see validate.py

    transitions = _transition_tensor(spec.fsm)
    labels = _label_tensor(spec.fsm)

    # Canonical order: constraints sorted by `.id()`, then the goal (if any)
    # in its own final slot. See module docstring for why this is stable
    # across isomorphic constructions and across the C1-int A/B pair.
    items: list[tuple[Property, bool]] = [(prop, False) for prop in sorted(spec.properties, key=lambda p: p.id())]
    if spec.goal is not None:
        items.append((spec.goal, True))

    properties = torch.zeros((PROPERTY_SLOTS, PROPERTY_SLOT_DIM), dtype=torch.float64)
    slot_mask = torch.zeros(PROPERTY_SLOTS, dtype=torch.float64)
    for i, (prop, is_goal) in enumerate(items):
        properties[i] = _encode_property_slot(prop, is_goal=is_goal)
        slot_mask[i] = 1.0
    for i in range(len(items), PROPERTY_SLOTS):
        properties[i, _TYPE_OFFSET + _TYPE_INDEX["empty"]] = 1.0  # explicit "nothing here", not bare zeros

    return SpecFeatures(transitions=transitions, labels=labels, properties=properties, slot_mask=slot_mask)


def state_marginal(fsm: FSM, event_dist: torch.Tensor) -> torch.Tensor:
    """The unconditional, dynamics-only FSM-state marginal (`PROTOCOL.md` §2
    item 2), `[T + 1, STATE_SLOTS]`, float64.

    `event_dist` is `[T, N_EVENTS]`, a per-step probability distribution over
    `EVENTS` -- produced upstream (e.g. softmax of L3's own logits); this
    function does not see, and does not need, any monitor or satisfaction
    quantity. Propagation is the ordinary mean-field update over the FSM's
    own completed transition tensor (`_transition_tensor`, shared with
    `encode_spec` so the two can never silently disagree on what "undefined"
    means):

        marginal[t+1, s'] = sum_{s, a} marginal[t, s] * event_dist[t, a] * transitions[s, a, s']

    Mass on an event undefined at the current state is routed to, and stays
    in, the sink row -- never renormalised away. Because every row of
    `transitions` (real or sink) sums to exactly 1 over its target axis, and
    `event_dist[t]` sums to 1, total mass is conserved at every step by
    construction: `marginal[t].sum() == 1` is an algebraic identity here, not
    an empirical property to hope for.

    **Rows are accumulated in a list and stacked once, never written in place
    into a preallocated buffer.** Writing `marginal[t + 1] = ...` row by row
    bumps the buffer's autograd version counter, and the next step reads
    `marginal[t]` out of that same buffer -- so `backward()` raises *"one of the
    variables needed for gradient computation has been modified by an inplace
    operation"* for **every** horizon, including `T = 1`. That breaks the whole
    reason this function returns a differentiable tensor: Rock 5 optimises
    relaxed events through exactly this path (`PROTOCOL.md` §6.2), and L3's
    gradient with respect to its event distribution runs through it too. The
    in-place version was measurably broken; this one is checked by an explicit
    autograd test.
    """
    validate_fsm(fsm)
    if event_dist.ndim != 2 or event_dist.shape[1] != N_EVENTS:
        raise ValidationError(f"state_marginal: event_dist must have shape [T, {N_EVENTS}], got {tuple(event_dist.shape)}")
    horizon = event_dist.shape[0]
    if not 1 <= horizon <= T_MAX:
        raise ValidationError(f"state_marginal: horizon {horizon} outside 1..T_MAX={T_MAX}")

    event_dist = event_dist.to(torch.float64)
    trans = _transition_tensor(fsm)

    initial = torch.zeros(STATE_SLOTS, dtype=torch.float64)
    initial[fsm.initial] = 1.0

    rows = [initial]
    for t in range(horizon):
        joint = rows[-1].unsqueeze(1) * event_dist[t].unsqueeze(0)  # [STATE_SLOTS, N_EVENTS]
        rows.append(torch.einsum("sa,sab->b", joint, trans))
    return torch.stack(rows)


def hard_state_marginal(fsm: FSM, events: Sequence[str]) -> torch.Tensor:
    """The same `[T + 1, STATE_SLOTS]` marginal as `state_marginal`, as exact
    one-hots, derived via `fsm.derive_states` -- the project's single
    state-derivation path (R2, `fsm.py`). Never a second reimplementation of
    state propagation. `SINK` is mapped to `SINK_ROW`; `SINK` itself is never
    used as a tensor index.
    """
    validate_fsm(fsm)
    if len(events) == 0:
        raise ValidationError("hard_state_marginal: events must be non-empty")
    if len(events) > T_MAX:
        raise ValidationError(f"hard_state_marginal: len(events)={len(events)} exceeds T_MAX={T_MAX}")
    for event in events:
        if event not in _EVENT_INDEX:
            raise ValidationError(f"hard_state_marginal: unknown event {event!r}")

    states = derive_states(fsm, events)
    marginal = torch.zeros((len(states), STATE_SLOTS), dtype=torch.float64)
    for t, state in enumerate(states):
        row = SINK_ROW if state == SINK else state
        marginal[t, row] = 1.0
    return marginal


def encode_events(events: Sequence[str]) -> torch.Tensor:
    """The events channel (`PROTOCOL.md` §2 item 1): a hard one-hot
    per-step encoding, `[T, N_EVENTS]`, float64, `T = len(events)`.

    Unpadded on purpose -- see the module docstring's "Not here,
    deliberately". A soft per-step distribution is not built here at all: it
    is consumed directly as `state_marginal`'s `event_dist` argument.
    """
    if len(events) == 0:
        raise ValidationError("encode_events: events must be non-empty")
    if len(events) > T_MAX:
        raise ValidationError(f"encode_events: len(events)={len(events)} exceeds T_MAX={T_MAX}")

    tensor = torch.zeros((len(events), N_EVENTS), dtype=torch.float64)
    for t, event in enumerate(events):
        if event not in _EVENT_INDEX:
            raise ValidationError(f"encode_events: unknown event {event!r} at step {t}")
        tensor[t, _EVENT_INDEX[event]] = 1.0
    return tensor


def relabel_states(spec: Spec, permutation: Sequence[int]) -> Spec:
    """Relabel `spec.fsm`'s states by `permutation` and return a new `Spec`.

    `permutation[old_state]` is `old_state`'s new id: a bijection on
    `range(fsm.n_states)`. `transitions`, `labels` and `initial` are permuted
    consistently; **events and properties are untouched** -- they name atomic
    propositions and events, never state ids (`canonical.py`'s module
    docstring makes the same observation for the same reason) -- so a
    relabelling changes no event, no property, and therefore no verdict.
    """
    validate_spec(spec)
    fsm = spec.fsm
    n = fsm.n_states
    if len(permutation) != n or sorted(permutation) != list(range(n)):
        raise ValidationError(f"relabel_states: permutation must be a bijection on range({n}), got {permutation!r}")

    new_labels = {permutation[state]: labels for state, labels in fsm.labels.items()}
    new_transitions = {
        (permutation[state], event): permutation[target] for (state, event), target in fsm.transitions.items()
    }
    new_fsm = FSM(n_states=n, transitions=new_transitions, initial=permutation[fsm.initial], labels=new_labels)
    return Spec(fsm=new_fsm, properties=spec.properties, goal=spec.goal)

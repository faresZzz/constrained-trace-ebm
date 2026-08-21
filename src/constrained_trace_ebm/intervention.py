"""C1-int: exact intervention witnesses on the A/B `Never` contrast (PLAN.md Rock 2).

**Why this claim exists, and why it is a different claim from C1.** C1 shows a
model's energy tracks *something more than event statistics* -- it does not
show *which part of the spec* the model is reading. `specs.build_specs_for_root`
attaches three specs (A/B/C) to one shared FSM root; A and B are built so that
`RespondWithin` (trigger, response, deadline) and `Reach` (target, deadline) are
the *same objects*, bit-identical, and only `Never` differs (`specs.py`'s module
docstring guarantees and tests this -- `_build_specs_for_root_with_reason`
constructs B by reusing A's `RespondWithin` unchanged; see
`test_specs.py::test_role_b_changes_only_never`). Because A and B share one FSM
and one labelling, **the derived-state sequence of any given trace is bit-
identical whether it is checked against A or against B** -- `fsm.derive_states`
depends only on `(fsm, events)`, never on which spec's properties are being
checked. If a model's score ranks a trace pair one way under A and the opposite
way under B, that reversal cannot be explained by anything in the rollout (it
is the same rollout, the same states, the same FSM) -- the only thing that
differs between A and B is the *encoding of the `Never` constraint itself*.
This is the entire argument for why the intervention isolates spec-reading
specifically, not merely "more than surface statistics" in general.

**The witnesses this module builds.** For a certified A/B pair sharing one
`fsm_hash`, two length-`horizon` event sequences:

- `x`: accepted under A's L1 verdict, rejected under B's -- a witness of the
  set difference `L(A) - L(B)`;
- `y`: accepted under B's, rejected under A's -- a witness of `L(B) - L(A)`.

Whether a model's score obeys `E_A(x) < E_A(y)` *and* `E_B(x) > E_B(y)` (two
independent inequalities, chance rate 0.25, against PROTOCOL.md §3's 0.50
threshold) is the actual claim; this module only builds the `(x, y)` witness
pairs the claim is evaluated on, not the evaluation itself.

**Why the search must be exact, and what `None` means.** The corpus this
replaces searched for such pairs by sampling and found only 27 of the 30
`fsm_hash` roots it needed -- an artifact of a stochastic search budget, not a
property of the FSMs it was searching. A budget-limited search cannot tell
"this pair does not exist" apart from "I did not draw it in time", so the 27/30
number was never interpretable as a structural fact about the corpus. Every
search in this module instead explores the *entire* bounded search space
before concluding a pair does not exist, so a `None` return is a **proof of
non-existence within the declared bounds**, not "not found". No retry, no
resampling, no budget anywhere in this module backs off from that guarantee --
see `language_difference_witness`'s docstring for the exact argument.

**Determinism.** Every search below breaks ties **lexicographically on the
event sequence, in `fsm.EVENTS`'s declared order** -- not Python's default
string ordering, which does not agree with it (`EVENTS = ("req0", "req1",
"rel0", "rel1", "tick", "reset")`; alphabetically "reset" < "tick", but in
`EVENTS` order "tick" comes first). Two calls, in the same or different
processes, with the same inputs return the exact same witness -- see
`tests/test_intervention.py`'s cross-process reproducibility test and its
explicit same-length-multiple-witnesses tie-break test.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from constrained_trace_ebm.fsm import EVENTS, T_MAX, Spec, Trace
from constrained_trace_ebm.identity import fsm_hash
from constrained_trace_ebm.monitors import REJECT, compile_monitor
from constrained_trace_ebm.oracle import all_transitions_legal, check
from constrained_trace_ebm.properties import Never, Property
from constrained_trace_ebm.specs import HORIZONS, RootSpecs
from constrained_trace_ebm.validate import ValidationError

__all__ = [
    "InterventionQuadruple",
    "RegistryTooSmallError",
    "audit_quadruple",
    "build_quadruple",
    "build_registry",
    "language_difference_witness",
]


@dataclass(frozen=True)
class InterventionQuadruple:
    """One certified C1-int instance: `spec_a`/`spec_b` share `fsm_hash` (and,
    by `specs.py`'s own guarantee, differ in exactly their `Never`), `x` is
    accepted by `spec_a` and rejected by `spec_b`, `y` the reverse -- both
    exact witnesses of the (possibly empty, per `language_difference_witness`)
    language difference at `horizon`. `fsm_hash` is carried verbatim rather
    than re-derived so a corpus-assembly step can join this table against
    `descriptors.near_cluster_ids`' per-`fsm_hash` output (PLAN.md's seventh
    audit point, R6) without recomputing BLISS canonicalisation here -- this
    module exposes the join key, `descriptors.py` owns the clustering itself.
    """

    fsm_hash: str
    spec_a: Spec
    spec_b: Spec
    x: tuple[str, ...]
    y: tuple[str, ...]
    horizon: int


def _never_of(spec: Spec) -> Never | None:
    """The spec's single `Never` constraint, or `None` if it does not carry
    exactly one -- used both by `build_quadruple`'s loud precondition check
    and by `audit_quadruple`'s point 2, so the two never drift apart."""
    nevers = [p for p in spec.properties if isinstance(p, Never)]
    return nevers[0] if len(nevers) == 1 else None


def _non_never_properties(spec: Spec) -> tuple[Property, ...]:
    """`spec.properties` with the `Never` slot removed -- the part of the
    constraint set that must stay bit-identical between A and B (point 3)."""
    return tuple(p for p in spec.properties if not isinstance(p, Never))


def language_difference_witness(
    spec_accept: Spec, spec_reject: Spec, horizon: int
) -> tuple[str, ...] | None:
    """The lexicographically smallest (in `EVENTS` order) length-`horizon`
    event sequence that `oracle.check` would accept under `spec_accept` and
    reject under `spec_reject`, or `None` if no such sequence exists -- an
    **exhaustive** result over every length-`horizon` sequence in the bounded
    search space, never a "did not find" from a truncated one. Callers pass a
    spec pair sharing one FSM (see the precondition check below); it witnesses
    `L(spec_accept) - L(spec_reject)` at exactly `horizon` events.

    **Algorithm.** BFS/DP over the product `FSM x monitor(spec_accept) x
    monitor(spec_reject)`, layered by step count `0..horizon`. A node is
    `(fsm_state, accept_monitor_state, reject_monitor_state)`; both monitors
    are `monitors.compile_monitor`'s exact, deterministic compilation of
    `spec.properties` (never `spec.goal` -- C1-int is a verification claim,
    matching `oracle.check`, which likewise never consults `.goal`). At each
    layer, every node keeps only the lexicographically smallest event-index
    prefix that reaches it; this collapse is exact, not an approximation,
    because both the FSM and the compiled monitors are deterministic, so two
    different prefixes reaching the *same* node have identical futures --
    keeping only the smaller one can never discard the sequence that would
    have produced the overall smallest final answer. The final layer (step
    `horizon`) is scanned for nodes where the accept monitor accepts
    (`!= REJECT`) and the reject monitor rejects (`== REJECT`); the smallest
    surviving prefix, if any, is the answer.

    **Pruning, not approximation.** A node whose accept-monitor component is
    already `REJECT` is never expanded further: `REJECT` is `monitors.py`'s
    single absorbing state (every further event maps `REJECT -> REJECT`), so
    such a node can *never* reach an accepting node again, regardless of which
    events follow. Dropping it from the search removes no valid witness -- it
    removes only continuations that were already provably dead -- and it is
    what keeps the search inside the bound the module docstring states
    (`|fsm states| x |accept states| x |reject states| x horizon`, at most
    `10 x 128 x 128 x 30`, and in practice far smaller since `Never`/
    `RespondWithin` monitors compiled alone are small). Illegal transitions
    (an event undefined from the current FSM state) are never taken at all --
    both `x` and `y` must be legal walks of the FSM by construction, not
    merely by a later check.

    **`None` is a proof, not a failure to find.** The search above explores
    the full bounded space and returns `None` only when the accepting-final-
    layer scan is empty after exhausting every layer -- see the module
    docstring's argument for why this distinction is the entire reason this
    module exists.

    Precondition (checked, not assumed -- see the module docstring's opening
    argument): `spec_accept.fsm == spec_reject.fsm`, bit-identical (not merely
    isomorphic -- `identity.fsm_hash` would accept a relabelled copy, which
    would silently misalign the two monitors' shared `fsm_state` index; plain
    dataclass equality is the stronger, cheaper, and correct check for this
    specific use). Raises `ValidationError` if it does not hold.
    """
    if not (1 <= horizon <= T_MAX):
        raise ValidationError(f"language_difference_witness: horizon {horizon} outside 1..T_MAX={T_MAX}")
    if spec_accept.fsm != spec_reject.fsm:
        raise ValidationError(
            "language_difference_witness: spec_accept.fsm and spec_reject.fsm must be bit-identical"
        )

    fsm = spec_accept.fsm
    monitor_accept = compile_monitor(spec_accept)
    monitor_reject = compile_monitor(spec_reject)

    Node = tuple[int, int, int]
    start: Node = (fsm.initial, monitor_accept.initial, monitor_reject.initial)
    layer: dict[Node, tuple[int, ...]] = {start: ()}

    for _ in range(horizon):
        next_layer: dict[Node, tuple[int, ...]] = {}
        for (state, accept_state, reject_state), prefix in layer.items():
            if accept_state == REJECT:
                continue  # absorbed: no continuation can ever accept again -- see docstring
            for event_index, event in enumerate(EVENTS):
                target = fsm.transitions.get((state, event))
                if target is None:
                    continue  # illegal from this state: not a legal FSM walk
                next_accept = monitor_accept.delta[accept_state][state][event_index]
                next_reject = monitor_reject.delta[reject_state][state][event_index]
                node = (target, next_accept, next_reject)
                candidate = prefix + (event_index,)
                existing = next_layer.get(node)
                if existing is None or candidate < existing:
                    next_layer[node] = candidate
        layer = next_layer
        if not layer:
            return None  # nothing survives -- no later layer can repopulate from an empty one

    best: tuple[int, ...] | None = None
    for (_state, accept_state, reject_state), prefix in layer.items():
        if accept_state == REJECT or reject_state != REJECT:
            continue
        if best is None or prefix < best:
            best = prefix
    return None if best is None else tuple(EVENTS[i] for i in best)


def _assert_role_a_b_contract(spec_a: Spec, spec_b: Spec) -> None:
    """Verify -- per the task's explicit instruction, do not assume -- the
    contract `specs.py` already guarantees and tests: `spec_a`/`spec_b` share
    one bit-identical FSM, carry exactly one `Never` each, those two `Never`s
    actually differ, and every other slot (`RespondWithin`, its deadline,
    `Reach`, its deadline) is bit-identical. Raises `ValidationError` loudly
    rather than silently trusting a `specs.py` under concurrent modification.
    """
    if spec_a.fsm != spec_b.fsm:
        raise ValidationError("build_quadruple: spec_a.fsm and spec_b.fsm are not bit-identical")
    never_a, never_b = _never_of(spec_a), _never_of(spec_b)
    if never_a is None or never_b is None:
        raise ValidationError("build_quadruple: spec_a and spec_b must each carry exactly one Never")
    if never_a == never_b:
        raise ValidationError("build_quadruple: spec_a and spec_b have an identical Never -- no A/B contrast")
    if _non_never_properties(spec_a) != _non_never_properties(spec_b) or spec_a.goal != spec_b.goal:
        raise ValidationError(
            "build_quadruple: spec_a and spec_b must be bit-identical outside their Never"
        )


def build_quadruple(root_specs: RootSpecs, horizon: int) -> InterventionQuadruple | None:
    """Build the C1-int quadruple for `root_specs`'s A/B pair at `horizon`, or
    `None` if the root is **ineligible** -- either language difference is
    empty (`language_difference_witness` returns `None` in that direction).
    Never raises for ineligibility; it only raises (via
    `_assert_role_a_b_contract`) if `root_specs.specs["A"]`/`["B"]` violate the
    A/B contract `specs.py` is supposed to guarantee, which is a bug to
    surface, not a normal outcome to count.
    """
    spec_a = root_specs.specs["A"]
    spec_b = root_specs.specs["B"]
    _assert_role_a_b_contract(spec_a, spec_b)

    x = language_difference_witness(spec_a, spec_b, horizon)
    if x is None:
        return None
    y = language_difference_witness(spec_b, spec_a, horizon)
    if y is None:
        return None

    return InterventionQuadruple(
        fsm_hash=root_specs.fsm_hash, spec_a=spec_a, spec_b=spec_b, x=x, y=y, horizon=horizon
    )


class RegistryTooSmallError(RuntimeError):
    """Raised by `build_registry` when fewer than `target` roots yielded an
    eligible C1-int quadruple. A partial registry is never returned in
    silence: the whole point of pre-registering a fixed target (PROTOCOL.md)
    is that a caller downstream cannot quietly train or evaluate on fewer
    roots than the protocol commits to without an explicit, loud signal that
    it happened.
    """


def build_registry(
    root_specs_list: Sequence[RootSpecs], target: int = 30
) -> tuple[InterventionQuadruple, ...]:
    """Exactly `target` `InterventionQuadruple`s over `target` pairwise-distinct
    `fsm_hash` roots, drawn from `root_specs_list` in order, or a loud
    `RegistryTooSmallError` naming the count actually reached -- never a
    partial registry returned in silence.

    `root_specs_list` must already be restricted to the held-out roots the
    corpus's split reserves for C1-int (never training roots): choosing that
    split is the caller's responsibility, not this function's -- this
    function only verifies that whatever it is given does not repeat an
    `fsm_hash` across the roots it accepts, and stops as soon as `target` is
    reached (an early root that fails to certify does not block a later one).

    **Horizon.** `InterventionQuadruple` carries a single `horizon`, but
    `specs.RootSpecs` certifies each root at every entry of `specs.HORIZONS`.
    For each root this function tries `HORIZONS` in the module's declared
    (ascending) order and keeps the first horizon that certifies -- language-
    difference feasibility is not guaranteed to be monotone in horizon (an
    exact-length witness that exists at 14 events is not guaranteed to extend
    to a legal, still-distinguishing 30-event one, and vice versa), so trying
    only one fixed horizon per root would undercount eligibility for no
    principled reason; trying the smallest first is the cheaper search and
    the more economical trace whenever it already succeeds. This is a design
    choice the task brief left open, recorded here rather than silently
    picked.
    """
    quadruples: list[InterventionQuadruple] = []
    seen_hashes: set[str] = set()

    for root_specs in root_specs_list:
        if len(quadruples) >= target:
            break
        if root_specs.fsm_hash in seen_hashes:
            continue  # defensive: verify uniqueness ourselves, never trust the caller's list blindly
        for horizon in HORIZONS:
            quadruple = build_quadruple(root_specs, horizon)
            if quadruple is not None:
                quadruples.append(quadruple)
                seen_hashes.add(root_specs.fsm_hash)
                break

    if len(quadruples) < target:
        raise RegistryTooSmallError(
            f"build_registry: only {len(quadruples)}/{target} roots yielded an eligible C1-int "
            f"quadruple out of {len(root_specs_list)} candidates offered -- refusing to return a "
            "partial registry silently."
        )

    result = tuple(quadruples[:target])
    assert len({q.fsm_hash for q in result}) == len(result), "build_registry: duplicate fsm_hash in result"
    return result


def audit_quadruple(
    q: InterventionQuadruple, registry: Sequence[InterventionQuadruple] | None = None
) -> dict[str, object]:
    """Six independent, exactly-recomputed checks on `q` -- never a read of a
    stored verdict field, since `InterventionQuadruple` stores none: only the
    specs and the raw event tuples. Returns one boolean per check plus
    `"passed"`, their conjunction.

    1. `"same_fsm_canonical"` -- `identity.fsm_hash(spec_a.fsm) ==
       identity.fsm_hash(spec_b.fsm) == q.fsm_hash`, the canonical (up-to-
       relabelling) identity `specs.py`'s module docstring promises.
    2. `"exactly_one_never_changed"` -- both specs carry exactly one `Never`,
       and the two differ.
    3. `"other_slots_identical"` -- every property besides `Never` (in
       practice `RespondWithin`, deadline included since it is part of the
       dataclass) and `.goal` (the `Reach`, deadline included) compare `==`
       between A and B.
    4. `"traces_legal_for_fsm"` -- both `x` and `y` are legal walks (every
       transition defined) of *both* `spec_a.fsm` and `spec_b.fsm`
       independently, so this check stays meaningful even when check 1 has
       already failed (two different FSMs) rather than raising or silently
       picking one side.
    5. `"verdicts_opposed"` -- `oracle.check`, called fresh on each of the
       four `(spec, trace)` pairs, confirms `spec_a` accepts `x` and rejects
       `y`, `spec_b` rejects `x` and accepts `y`.
    6. `"witnesses_unique"` -- `q.x != q.y` always; additionally, when
       `registry` is given, neither `q.x` nor `q.y` appears as either witness
       of any *other* quadruple in `registry`. `audit_quadruple(q)` alone (no
       registry) can only ever see one quadruple, so it checks the one
       uniqueness fact available at that scope (`x != y`) and passes the
       broader cross-registry fact through as an opt-in second argument --
       `build_registry`'s own per-`fsm_hash` uniqueness guarantee is the
       complementary, root-level half of "unique in the registry"; this is
       the trace-level half.

    Point 7 of PLAN.md's audit ("no training near-duplicate cluster") depends
    on `descriptors.near_cluster_id`, which belongs to the corpus-assembly
    step, not this module -- `InterventionQuadruple.fsm_hash` is the join key
    that step needs (see its own docstring); it is exposed, not re-implemented
    here.
    """
    fsm_a, fsm_b = q.spec_a.fsm, q.spec_b.fsm
    hash_a, hash_b = fsm_hash(fsm_a), fsm_hash(fsm_b)
    same_fsm_canonical = hash_a == hash_b == q.fsm_hash

    never_a, never_b = _never_of(q.spec_a), _never_of(q.spec_b)
    exactly_one_never_changed = never_a is not None and never_b is not None and never_a != never_b

    other_slots_identical = (
        _non_never_properties(q.spec_a) == _non_never_properties(q.spec_b) and q.spec_a.goal == q.spec_b.goal
    )

    x_trace, y_trace = Trace(events=q.x), Trace(events=q.y)
    traces_legal_for_fsm = (
        all_transitions_legal(fsm_a, x_trace)
        and all_transitions_legal(fsm_b, x_trace)
        and all_transitions_legal(fsm_a, y_trace)
        and all_transitions_legal(fsm_b, y_trace)
    )

    verdict_a_x = check(q.spec_a, x_trace)
    verdict_b_x = check(q.spec_b, x_trace)
    verdict_a_y = check(q.spec_a, y_trace)
    verdict_b_y = check(q.spec_b, y_trace)
    verdicts_opposed = (
        verdict_a_x.valid and not verdict_b_x.valid and verdict_b_y.valid and not verdict_a_y.valid
    )

    witnesses_unique = q.x != q.y
    if witnesses_unique and registry is not None:
        other_witnesses = {t for r in registry if r is not q for t in (r.x, r.y)}
        witnesses_unique = q.x not in other_witnesses and q.y not in other_witnesses

    checks = {
        "same_fsm_canonical": same_fsm_canonical,
        "exactly_one_never_changed": exactly_one_never_changed,
        "other_slots_identical": other_slots_identical,
        "traces_legal_for_fsm": traces_legal_for_fsm,
        "verdicts_opposed": verdicts_opposed,
        "witnesses_unique": witnesses_unique,
    }
    checks["passed"] = all(checks.values())
    return checks

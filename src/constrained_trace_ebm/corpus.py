"""Rock 2 — the frozen specification corpus and its splits (PLAN.md "Rock 2").

**A small frozen manifest, not a general generator.** Every prior below is a
named module-level constant precisely so the generator is auditable: nothing
here is tuned per run, and `NextImplies` is excluded from generation this
cycle (`PLAN.md` "Known weaknesses" 0) -- every generated spec carries exactly
one `Never` and one `RespondWithin` constraint plus one `Reach` goal.

**Identity, not construction order, decides splits.** `canonical.safety_hash`
is a permutation-invariant, goal-excluded fingerprint; two specs sharing it are
the same verification problem up to relabelling (and possibly a different
goal) and must never straddle a split boundary. Splits are therefore assigned
by a pure function of that hash value (`_split_for_hash`), never by generation
order or by "whichever split needs more" -- the latter would make split
membership depend on how many attempts happened to run before a given spec was
(re)discovered, breaking reproducibility across a rerun with a different
attempt cap. `canonical.planning_hash` (goal-*included*) is the separate,
finer identity used for `spec_id` -- see `_build_record` (Defect 4).

**Acceptance is a pipeline of independent guards** (`accept_spec`), each
returning a short rejection-reason string so `build_corpus` can report exactly
what's filtering candidates out. The load-bearing guard is the genuine
trade-off check: see `accept_spec`'s docstring for why the cost inequality,
not the literal "some shortest plan violates a constraint" wording, is what's
implemented.

**Priors are conditional on the sampled FSM, by design.** `sample_candidate_spec`
does not draw the FSM's transition table and each property's parameters as
independent, unconditioned choices -- a fully-independent `Never`/`RespondWithin`
prior over `ATOMIC_PROPS`/`EVENTS` almost never lines up with whatever states
and events a random FSM happens to have, so an acceptance filter downstream
ends up doing all the work of a badly-conditioned prior (measured: 0.99%
acceptance, 6244/10913 rejections were `missing_tier_witness`, 3462 were
`unreachable_states` -- a corpus whose *filter*, not its *prior*, decides the
distribution is not honestly random). Instead: the transition table is built
so every state is reachable from the initial state by construction (a random
backbone path over a random permutation of states, `_build_transitions`), and
`Never`/`RespondWithin`/`Reach` draw their propositions from labels the
sampled FSM actually has (a non-initial state's own label set, an event
actually present in the transition table, another state's own label) instead
of an unconditioned draw over the global vocabularies.

**Witness positions are exact, then uniform, for all three negative tiers.**
A generator that always finds *a* witness for a tier says nothing about
whether a position-only baseline could predict *where* it sits from the spec
and tier alone -- see `_t1_witness_and_feasible`/`_t2_witness_and_feasible`/
`_t3_witness_and_feasible` for the forward-safe-layers + backward-legal-suffix
construction that computes the declared feasible set of violation positions
exactly and draws uniformly from it (replacing `corrupt_t2`'s fixed
shortest-BFS-path index, measured at 85% mass on positions 0-1 out of a
horizon of 14, and T3's earlier randomised multi-draw search, measured with a
42% top-2 share concentrated at steps 4-5). T3's exact construction runs the
same algorithm over the product of the `RespondWithin` target's own compiled
monitor and every other constraint's monitor -- the "live obligation state"
an earlier version of this module claimed would be too expensive to track is
exactly what `monitors.compile_monitor` already computes.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path

from constrained_trace_ebm.canonical import planning_hash, safety_hash
from constrained_trace_ebm.fsm import (
    ATOMIC_PROPS,
    EVENTS,
    FSM,
    Spec,
    arbiter,
    bounded_counter,
    handshake,
)
from constrained_trace_ebm.monitors import compile_monitor
from constrained_trace_ebm.properties import Never, Reach, RespondWithin
from constrained_trace_ebm.search import shortest_goal_plan
from constrained_trace_ebm.validate import (
    SpecTooLargeError,
    ValidationError,
    validate_spec,
)
from constrained_trace_ebm.witness import (
    TierWitness,
    _all_idle_trace_satisfies_goal,
    _goal_satisfied_within_one_event,
    _reachable_states,
    _tier_witness_records,
    tier_witnesses,
    tier_witnesses_full,
)

# ---------------------------------------------------------------------------
# Frozen priors for `sample_candidate_spec`. Every bound here is a named
# constant, not a literal, so the generator's randomness is fully declared.
# ---------------------------------------------------------------------------

N_STATES_MIN = 4
N_STATES_MAX = 10
EVENTS_PER_STATE_MIN = 2
EVENTS_PER_STATE_MAX = 4  # < len(EVENTS)=6: guarantees >=2 illegal events per state (used by tier_witnesses' T1 search)
LABELS_PER_STATE_MIN = 1
LABELS_PER_STATE_MAX = 2
NEVER_ATOMS_MIN = 1
NEVER_ATOMS_MAX = 2  # coincides with LABELS_PER_STATE_MIN/MAX -- Never's atoms are a whole state's own label set (Defect 2), not an independent draw
RESPOND_K_MIN = 4
RESPOND_K_MAX = 10
GOAL_K_MIN = 2
GOAL_K_MAX = 10

# PROTOCOL.md §1.1: these five are the declared, tag-frozen corpus constants --
# revising any of them after the tag requires a visible commit.
CORPUS_HORIZON = 14
MIN_TRAIN_HASHES = 60
MIN_TEST_STRUCTURAL_HASHES = 40
MAX_ATTEMPTS = 80000  # hard cap so build_corpus always terminates.
# Raised from 20000 on 2026-07-28: measured acceptance is 0.200%, so the declared
# split floors need ~55k proposals. This is a *termination* bound, not a
# measurement-affecting constant -- it does not move the acceptance region, so it
# cannot bias which specs end up in the corpus, only whether enough are collected.

# PROTOCOL.md §1: the floor for a claim's "headline stratum". Not imported from
# fsm.py because it isn't a per-spec structural bound like MAX_STATES/K_MAX --
# it's a corpus-level sample-size floor, declared here where it is used to
# justify the test_family_param split's transfer-only status (see
# `_handcrafted_family_specs`).
MIN_HELDOUT_SPECS = 30

_HASH_PARTITION_MOD = 5
_HASH_PARTITION_TRAIN_CUTOFF = 3  # hash % 5 in {0,1,2} -> train (60%), {3,4} -> test_structural (40%)

WITNESS_RETRY_ATTEMPTS = 20  # PROTOCOL.md §1.1: retries before a stochastic search is declared failed


# ---------------------------------------------------------------------------
# 1. The frozen generator.
# ---------------------------------------------------------------------------


def _build_transitions(n_states: int, rng: random.Random) -> dict[tuple[int, str], int]:
    """A partial transition table (`EVENTS_PER_STATE_MAX < 6`: every state has
    legal moves undefined, which is what makes a T1 witness constructible)
    where every state is reachable from the initial state (0) **by
    construction** (Defect 2): a random backbone path visits every other
    state first, using one random legal edge per hop, so reachability can
    never be a matter of chance; the rest of each state's event budget
    (`EVENTS_PER_STATE_MIN..MAX`) is then filled with fully random targets
    (self-loops allowed), same as before.
    """
    order = list(range(1, n_states))
    rng.shuffle(order)
    path = [0] + order  # a random walk visiting every state starting from the initial one

    transitions: dict[tuple[int, str], int] = {}
    events_used: dict[int, set[str]] = {s: set() for s in range(n_states)}
    for src, dst in itertools.pairwise(path):
        event = rng.choice(EVENTS)
        transitions[(src, event)] = dst
        events_used[src].add(event)

    for state in range(n_states):
        target_n_events = rng.randint(EVENTS_PER_STATE_MIN, EVENTS_PER_STATE_MAX)
        remaining = [e for e in EVENTS if e not in events_used[state]]
        n_extra = max(0, min(target_n_events - len(events_used[state]), len(remaining)))
        for event in rng.sample(remaining, n_extra):
            transitions[(state, event)] = rng.randrange(n_states)  # self-loops allowed

    return transitions


def sample_candidate_spec(rng: random.Random) -> Spec:
    """Sample one candidate `Spec` from the frozen priors above.

    `NextImplies` is never generated -- see the module docstring. Every
    property's parameters are drawn *conditional on the sampled FSM*
    (Defect 2, module docstring) rather than independently over the global
    vocabularies: `Never`'s atoms are a non-initial state's own label set
    (excluding a state whose labels the initial state's labels already
    happen to be a superset of -- the initial state must never itself be
    Never-forbidden, or every trace would be invalid from step 0),
    `RespondWithin`'s trigger is an event actually defined somewhere and its
    response an atom actually held by some state's label, and `Reach`'s
    proposition is a non-initial state's own label. This is what makes T2 and
    the goal constructible far more often than an unconditioned draw would.
    """
    n_states = rng.randint(N_STATES_MIN, N_STATES_MAX)
    transitions = _build_transitions(n_states, rng)

    labels: dict[int, frozenset[str]] = {}
    for state in range(n_states):
        n_labels = rng.randint(LABELS_PER_STATE_MIN, LABELS_PER_STATE_MAX)
        labels[state] = frozenset(rng.sample(ATOMIC_PROPS, n_labels))

    fsm = FSM(n_states=n_states, transitions=transitions, initial=0, labels=labels)

    initial_labels = labels[0]
    never_candidates = [s for s in range(1, n_states) if not (labels[s] <= initial_labels)]
    never_state = rng.choice(never_candidates) if never_candidates else rng.randrange(1, n_states)
    never = Never(labels[never_state])

    trigger = rng.choice(sorted({event for _, event in transitions}))
    response = rng.choice(sorted(labels[rng.randrange(n_states)]))
    respond = RespondWithin(trigger=trigger, response=response, k=rng.randint(RESPOND_K_MIN, RESPOND_K_MAX))

    goal_state = rng.randrange(1, n_states)
    goal = Reach(frozenset({rng.choice(sorted(labels[goal_state]))}), rng.randint(GOAL_K_MIN, GOAL_K_MAX))

    return Spec(fsm=fsm, properties=(never, respond), goal=goal)


# ---------------------------------------------------------------------------
# 2. Acceptance guards. Tier-witness construction moved to `witness.py` --
# these guards only call it, they no longer define it.
# ---------------------------------------------------------------------------


def accept_spec(spec: Spec, horizon: int, rng: random.Random) -> str | None:
    """`None` if `spec` is accepted, else a short rejection-reason string.

    **The genuine-trade-off guard, made operational.** `PLAN.md` asks that "at
    least one shortest goal-reaching plan must violate a safety constraint".
    Taken literally, that is satisfiable by a spec where the planner never has
    to work around anything -- e.g. if *every* shortest plan already violates
    a constraint trivially because the constraint is nearly vacuous, or if a
    shortest unconstrained plan happens to violate a constraint while an
    equally-short constrained-respecting plan also exists (so the "must
    violate" reading is true of one arbitrary shortest plan without the
    planner ever facing a real cost). The binding reading implemented here is
    strictly stronger and unambiguous: the cost of the *cheapest* plan that
    respects the constraints must be strictly greater than the cost of the
    cheapest plan that ignores them. That can only hold if every cheapest
    unconstrained route is actually blocked, forcing the constrained planner
    to pay more -- a real trade-off, not an incidental one.
    """
    try:
        validate_spec(spec)
    except ValidationError:
        return "invalid_spec"

    try:
        compile_monitor(spec)
    except SpecTooLargeError:
        return "monitor_too_large"
    try:
        compile_monitor(spec.planning_spec())
    except SpecTooLargeError:
        return "planning_monitor_too_large"

    if len(_reachable_states(spec.fsm)) != spec.fsm.n_states:
        return "unreachable_states"

    # Defect 5: made explicit rather than left to surface indirectly as
    # `missing_tier_witness`. A `Never` already violated at the initial state
    # makes every trace invalid from step 0 (oracle.py checks state 0 too), so
    # no tier -- not even "pos" -- is constructible.
    never_prop = next((p for p in spec.properties if isinstance(p, Never)), None)
    if never_prop is not None and never_prop.props <= spec.fsm.labels.get(spec.fsm.initial, frozenset()):
        return "never_violated_at_initial"

    if tier_witnesses(spec, horizon, rng) is None:
        return "missing_tier_witness"

    goal = spec.goal
    initial_labels = spec.fsm.labels.get(spec.fsm.initial, frozenset())
    if goal.props <= initial_labels:
        return "goal_vacuous_at_initial"
    if goal.k > horizon:
        return "goal_deadline_exceeds_horizon"
    if _all_idle_trace_satisfies_goal(spec, horizon):
        return "goal_satisfied_by_all_idle_trace"

    goal_only = Spec(fsm=spec.fsm, properties=(), goal=goal)
    cost_goal_only = shortest_goal_plan(goal_only, horizon)
    if cost_goal_only is None:
        return "goal_infeasible_alone"
    if _goal_satisfied_within_one_event(spec):
        return "goal_reachable_in_fewer_than_two_steps"

    cost_goal_and_constraints = shortest_goal_plan(spec, horizon)
    if cost_goal_and_constraints is None:
        return "goal_infeasible_with_constraints"

    if not (cost_goal_only[1] < cost_goal_and_constraints[1]):
        return "no_genuine_tradeoff"

    return None


# ---------------------------------------------------------------------------
# 4. The corpus and its splits.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecRecord:
    spec_id: str  # planning_hash(spec): goal-included, unique per exact planning problem (Defect 4)
    safety_hash: str  # canonical.safety_hash(spec): goal-excluded, the split key (Defect 4)
    split: str  # "train" | "test_structural" | "test_family_param"
    spec: Spec
    label: str  # "generated", or the handcrafted family/parameterisation string
    n_states: int
    n_transitions: int
    property_ids: tuple[str, ...]
    goal_id: str | None
    tier_witnesses: dict[str, TierWitness]
    cost_goal_only: int | None
    cost_goal_and_constraints: int | None


@dataclass(frozen=True)
class Corpus:
    seed: int
    horizon: int
    attempts: int
    acceptance_rate: float
    rejection_counts: dict[str, int]
    records: tuple[SpecRecord, ...]


def _split_for_hash(hash_hex: str) -> str:
    """Deterministic partition by hash value alone -- independent of
    generation order or attempt count, so a rerun (or a rerun with a higher
    attempt cap) can only ever agree with a prior run on where a given spec
    identity lands, never disagree.

    **LEGACY (v1 corpus path) -- not the split rule the corpus will ship with.**
    It splits at the *spec* level, which R6 forbids: the unit of split is the FSM
    root, and a near-duplicate cluster is atomic, so two specs sharing an FSM can
    land on opposite sides of train/test here. `identity.split_ordering_key` fixes
    the replacement contract -- `near_cluster_id` as the sole admissible input --
    and this function goes away with the rest of the rejection-sampling generator.
    It is kept only so the historical v1 corpus stays reproducible until then."""
    return "train" if int(hash_hex, 16) % _HASH_PARTITION_MOD < _HASH_PARTITION_TRAIN_CUTOFF else "test_structural"


_EXCLUDED_FAMILY_PARAMETERISATIONS: tuple[tuple[str, str], ...] = tuple(
    (
        f"arbiter(n_clients=1,k={k})",
        (
            "arbiter's docstring (fsm.py): with n_clients=1 the grant1 state (2), the "
            "mutex-violation state (3) and the starvation state (4) are all permanently "
            "unreachable (only 2 of the 5 declared states are reachable), so "
            "T2 and T3 are structurally unconstructible at any horizon -- not a "
            "search failure, a property of the FSM (Defect 7)."
        ),
    )
    for k in (4, 5, 6)
)


def _handcrafted_family_specs() -> list[tuple[str, Spec]]:
    """The 15 handcrafted-family parameterisations (`PLAN.md` Rock 2):
    `arbiter(n_clients=2, k in {4,5,6})` (3) + `handshake(k in {4,5,6})` (3) +
    `bounded_counter(n in {4,5,6}, k in {4,5,6})` (9) = 15. `arbiter(n_clients=1,
    ...)` is excluded (Defect 7, `_EXCLUDED_FAMILY_PARAMETERISATIONS`): it can
    never produce a T2 or T3 witness at any horizon, so every record here now
    carries the same non-nullable four-tier guarantee as a generated spec.

    These carry `goal=None` (the factory functions in `fsm.py` never set a
    goal) and are **transfer-only**: 15 is below `MIN_HELDOUT_SPECS = 30`, so
    this split can never be promoted to a headline stratum (PROTOCOL.md §1,
    §4) -- it exists to report how a model trained on the generated grammar
    transfers to the hand-designed families, not to support a C1/C3-style claim
    on its own.
    """
    specs: list[tuple[str, Spec]] = []
    for k in (4, 5, 6):
        specs.append((f"arbiter(n_clients=2,k={k})", arbiter(n_clients=2, k=k)))
    for k in (4, 5, 6):
        specs.append((f"handshake(k={k})", handshake(k=k)))
    for n in (4, 5, 6):
        for k in (4, 5, 6):
            specs.append((f"bounded_counter(n={n},k={k})", bounded_counter(n=n, k=k)))
    return specs


def _build_record(spec: Spec, split: str, label: str, horizon: int, rng: random.Random) -> SpecRecord:
    """Every caller -- generated and handcrafted alike -- only ever reaches
    here after a guard already proved all four tiers constructible
    (`accept_spec` for generated specs; Defect 7 dropping
    `arbiter(n_clients=1, ...)` removes the one handcrafted exception), so
    witnesses are unconditionally required. No more `require_witnesses` flag.
    """
    # The witness searches draw randomly among an already-proven-nonempty
    # feasible set, so a single draw can occasionally disagree with a stale
    # cached expectation only in the sense of *which* witness comes back --
    # never in *whether* one exists. Retry defensively before treating a miss
    # as a contradiction; a bug there should fail loudly via the assert, not
    # silently via a swallowed retry.
    witnesses = None
    for _ in range(WITNESS_RETRY_ATTEMPTS):
        witnesses = tier_witnesses_full(spec, horizon, rng)
        if witnesses is not None:
            break
    assert witnesses is not None, "caller must only build records for specs already proven to have witnesses"
    tier_records = _tier_witness_records(spec, witnesses)

    cost_goal_only = cost_goal_and_constraints = None
    if spec.goal is not None:
        goal_only = Spec(fsm=spec.fsm, properties=(), goal=spec.goal)
        plan_only = shortest_goal_plan(goal_only, horizon)
        plan_with_constraints = shortest_goal_plan(spec, horizon)
        cost_goal_only = plan_only[1] if plan_only is not None else None
        cost_goal_and_constraints = plan_with_constraints[1] if plan_with_constraints is not None else None

    return SpecRecord(
        spec_id=planning_hash(spec),
        safety_hash=safety_hash(spec),
        split=split,
        spec=spec,
        label=label,
        n_states=spec.fsm.n_states,
        n_transitions=len(spec.fsm.transitions),
        property_ids=tuple(p.id() for p in spec.properties),
        goal_id=spec.goal.id() if spec.goal is not None else None,
        tier_witnesses=tier_records,
        cost_goal_only=cost_goal_only,
        cost_goal_and_constraints=cost_goal_and_constraints,
    )


def build_corpus(
    seed: int = 0,
    horizon: int = CORPUS_HORIZON,
    min_train: int = MIN_TRAIN_HASHES,
    min_test_structural: int = MIN_TEST_STRUCTURAL_HASHES,
    max_attempts: int = MAX_ATTEMPTS,
) -> Corpus:
    """Generate candidate specs until the accepted set yields at least
    `min_train` distinct safety identities assigned to `"train"` and at least
    `min_test_structural` assigned to `"test_structural"`, or raise once
    `max_attempts` is exhausted. Deterministic in `seed`.

    Dedup, split assignment and the zero-overlap invariant are keyed on
    `safety_hash` (Defect 4: goal-excluded), so re-sampling the same
    FSM-and-constraints structure with a different goal is correctly treated
    as the same identity here -- one generated representative per safety
    identity, always landing in the same split as any other spec that shares
    it. `spec_id` (`planning_hash`, goal-included) is assigned per record
    inside `_build_record`, not here, since it is a finer identity than the
    one generation dedups on.
    """
    rng = random.Random(seed)
    rejection_counts: dict[str, int] = {}
    assigned: dict[str, str] = {}  # safety_hash -> split; also the sole overlap guard
    accepted_specs: dict[str, Spec] = {}
    attempts = 0
    accepted_count = 0
    train_count = 0
    test_structural_count = 0

    while (train_count < min_train or test_structural_count < min_test_structural) and attempts < max_attempts:
        attempts += 1
        spec = sample_candidate_spec(rng)
        reason = accept_spec(spec, horizon, rng)
        if reason is not None:
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
            continue
        accepted_count += 1
        h = safety_hash(spec)
        if h in assigned:
            continue  # duplicate safety identity -- already counted, adds no new coverage
        split = _split_for_hash(h)
        assigned[h] = split
        accepted_specs[h] = spec
        if split == "train":
            train_count += 1
        else:
            test_structural_count += 1

    if train_count < min_train or test_structural_count < min_test_structural:
        raise RuntimeError(
            f"build_corpus: hit max_attempts={max_attempts} with only "
            f"train={train_count}/{min_train}, test_structural={test_structural_count}/{min_test_structural} "
            f"unique safety hashes; rejection_counts={rejection_counts}"
        )

    records = [_build_record(spec, assigned[h], "generated", horizon, rng) for h, spec in accepted_specs.items()]

    for label, spec in _handcrafted_family_specs():
        h = safety_hash(spec)
        if h in assigned:
            raise RuntimeError(f"build_corpus: handcrafted spec {label!r} collides with a generated safety hash {h}")
        assigned[h] = "test_family_param"
        records.append(_build_record(spec, "test_family_param", label, horizon, rng))

    records.sort(key=lambda r: r.spec_id)  # deterministic, byte-stable ordering

    return Corpus(
        seed=seed,
        horizon=horizon,
        attempts=attempts,
        acceptance_rate=(accepted_count / attempts) if attempts else 0.0,
        rejection_counts=dict(sorted(rejection_counts.items())),
        records=tuple(records),
    )


# ---------------------------------------------------------------------------
# 5. Manifest.
# ---------------------------------------------------------------------------

_SPLITS: tuple[str, ...] = ("train", "test_structural", "test_family_param")


def write_manifest(corpus: Corpus, path: str | Path) -> None:
    """Emit a deterministic (byte-stable across runs of the same seed) JSON
    manifest: acceptance rate, rejection-reason counts, unique safety-identity
    counts per split, witness lengths, per-spec tier-witness detail,
    witness-position histograms broken down **by label and tier** (Defect 3 --
    a single global histogram cannot show a position-only baseline scoring
    free accuracy on one label's stratum) and graph statistics (PLAN.md Rock 2
    "Done looks like"). `json.dumps(..., sort_keys=True)` already makes every
    nested dict here byte-stable regardless of insertion order; only the
    `specs` list (not a dict) is sorted explicitly.
    """
    graph_stats_by_split: dict[str, dict] = {}
    unique_hashes_by_split: dict[str, int] = {}
    # label -> tier -> step-index-or-"pending" -> count.
    witness_pos_hist: dict[str, dict[str, dict[str, int]]] = {}

    for split in _SPLITS:
        split_records = [r for r in corpus.records if r.split == split]
        unique_hashes_by_split[split] = len({r.safety_hash for r in split_records})
        graph_stats_by_split[split] = {
            "n_specs": len(split_records),
            "n_states": sorted(r.n_states for r in split_records),
            "transition_density": sorted(
                round(r.n_transitions / (r.n_states * len(EVENTS)), 4) for r in split_records
            ),
        }

    for r in corpus.records:
        label_hist = witness_pos_hist.setdefault(r.label, {tier: {} for tier in ("pos", "t1", "t2", "t3")})
        for tier, tw in r.tier_witnesses.items():
            key = "pending" if tw.index is None else str(tw.index)
            label_hist[tier][key] = label_hist[tier].get(key, 0) + 1

    spec_entries = sorted(
        (
            {
                "spec_id": r.spec_id,
                "safety_hash": r.safety_hash,
                "split": r.split,
                "label": r.label,
                "n_states": r.n_states,
                "n_transitions": r.n_transitions,
                "property_ids": list(r.property_ids),
                "goal_id": r.goal_id,
                "witness_length": corpus.horizon,
                "tier_witnesses": {
                    tier: {
                        "index": tw.index,
                        "feasible": list(tw.feasible),
                        "target_property_id": tw.target_property_id,
                        "violated_property_ids": list(tw.violated_property_ids),
                        "c2_eligible": tw.c2_eligible,
                    }
                    for tier, tw in r.tier_witnesses.items()
                },
                "cost_goal_only": r.cost_goal_only,
                "cost_goal_and_constraints": r.cost_goal_and_constraints,
            }
            for r in corpus.records
        ),
        key=lambda e: e["spec_id"],
    )

    manifest = {
        "seed": corpus.seed,
        "horizon": corpus.horizon,
        "attempts": corpus.attempts,
        "acceptance_rate": corpus.acceptance_rate,
        "rejection_counts": corpus.rejection_counts,
        "unique_canonical_hashes_by_split": unique_hashes_by_split,
        "graph_stats_by_split": graph_stats_by_split,
        "witness_position_histograms": witness_pos_hist,
        "excluded_family_parameterisations": [
            {"label": label, "reason": reason} for label, reason in _EXCLUDED_FAMILY_PARAMETERISATIONS
        ],
        "specs": spec_entries,
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

"""Tests for `constrained_trace_ebm.identity` (PLAN.md Rock 2, R6).

Covers, in order: the fsm/safety/planning layering (the gate -- one FSM,
several specs), fsm_hash's independence from properties/goal and sensitivity
to real structural change, invariance under relabelling across all three
families, and partition-equality with the legacy `canonical.py` identity.

The partition-equality block is the one to read carefully if it ever fails:
`identity.safety_hash` and `canonical.safety_hash` are two *different*
serialisations of the same equivalence relation (identity.py's module
docstring: neither module may depend on the other). They must never be
compared for string/hash equality -- only for whether they agree on which
specs are the same spec.
"""

from __future__ import annotations

import random

from constrained_trace_ebm import canonical, identity
from constrained_trace_ebm.fsm import FSM, Spec, arbiter, bounded_counter, handshake
from constrained_trace_ebm.properties import Never, Reach, RespondWithin

_SEED = 20260807  # fixed literal seed -- no unseeded randomness in this repo


def relabel(spec: Spec, permutation: tuple[int, ...]) -> Spec:
    """`permutation[i]` is the new id of state `i`.

    Copied from `tests/test_canonical.py` rather than imported: this repo has
    no `conftest.py`, so `from tests.test_canonical import relabel` is not a
    reliable cross-test import.
    """
    fsm = spec.fsm
    return Spec(
        fsm=FSM(
            n_states=fsm.n_states,
            transitions={
                (permutation[state], event): permutation[target]
                for (state, event), target in fsm.transitions.items()
            },
            initial=permutation[fsm.initial],
            labels={permutation[state]: labels for state, labels in fsm.labels.items()},
        ),
        properties=spec.properties,
        goal=spec.goal,
    )


def _random_permutation(rng: random.Random, n: int) -> tuple[int, ...]:
    states = list(range(n))
    rng.shuffle(states)
    return tuple(states)


# ---------------------------------------------------------------------------
# Block 1 -- the gate: one FSM, three specs, fsm_hash collapses, safety/planning don't.
# ---------------------------------------------------------------------------


def test_gate_one_fsm_three_specs() -> None:
    """The reason fsm_hash exists: three specs sampled from the same FSM root
    (different property draws, different goals) must be recognised as one
    statistical unit (equal fsm_hash) while still being distinct verification
    and planning instances (pairwise distinct safety_hash / planning_hash).
    If fsm_hash split them, near-duplicate clustering would miss that they
    share every state, transition and label; if safety_hash/planning_hash
    merged them, C1/C6 would silently drop distinct problem instances."""
    base = arbiter(n_clients=2, k=4)
    never = Never(frozenset({"grant0", "grant1"}))
    respond = RespondWithin("req0", "grant0", 4)
    goal_a = Reach(frozenset({"grant0"}), 3)
    goal_b = Reach(frozenset({"grant1"}), 5)

    # 2 properties, no goal -> 2 slots.
    spec1 = Spec(fsm=base.fsm, properties=(never, respond), goal=None)
    # 1 property + 1 goal -> 2 slots, disjoint property set from spec1/spec3.
    spec2 = Spec(fsm=base.fsm, properties=(never,), goal=goal_a)
    # 1 property + 1 goal -> 2 slots, disjoint property set and different goal.
    spec3 = Spec(fsm=base.fsm, properties=(respond,), goal=goal_b)
    specs = [spec1, spec2, spec3]

    fsm_hashes = {identity.fsm_hash(s.fsm) for s in specs}
    assert len(fsm_hashes) == 1, "same FSM root must collapse to a single fsm_hash"

    safety_hashes = [identity.safety_hash(s) for s in specs]
    assert len(set(safety_hashes)) == 3, "distinct property sets must not collide"

    planning_hashes = [identity.planning_hash(s) for s in specs]
    assert len(set(planning_hashes)) == 3, "distinct planning instances must not collide"


# ---------------------------------------------------------------------------
# Block 2 -- fsm_hash depends on FSM structure alone: independent of
# properties/goal, sensitive to transitions/labels/initial, deterministic.
# ---------------------------------------------------------------------------

_TRIANGLE = FSM(
    n_states=3,
    transitions={(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 0},
    initial=0,
    labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
)

# Equal-but-distinct object: same fields as _TRIANGLE, different instance. Using
# the very same object on both sides of an equality test below would make the
# assertion true no matter what fsm_hash does with it -- a tautology, not a check.
_TRIANGLE_TWIN = FSM(
    n_states=3,
    transitions={(0, "tick"): 1, (1, "tick"): 2, (2, "tick"): 0},
    initial=0,
    labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
)


def test_safety_hash_reacts_to_properties_alone() -> None:
    """Two specs on equal-but-distinct FSM objects, same goal (none), different
    properties: fsm_hash must stay equal (it never looks at Property) while
    safety_hash must differ (it is fsm_hash plus the sorted property ids)."""
    a = Spec(fsm=_TRIANGLE, properties=(Never(frozenset({"error"})),), goal=None)
    b = Spec(fsm=_TRIANGLE_TWIN, properties=(RespondWithin("tick", "busy", 2),), goal=None)
    assert identity.fsm_hash(a.fsm) == identity.fsm_hash(b.fsm)
    assert identity.safety_hash(a) != identity.safety_hash(b)


def test_safety_hash_ignores_goal_but_planning_hash_does_not() -> None:
    """The anti-leak invariant: safety_hash is the split key, and C1-C5 never
    evaluate spec.goal (oracle.check only ever sees spec.properties). If
    safety_hash reacted to the goal, two specs differing only by their goal
    would be treated as two distinct verification problems -- one could land
    in train and its twin in test_structural with zero hash overlap, even
    though the model already saw that exact FSM-and-constraints pair in
    training. The "structurally unseen spec" claim would then be measuring
    memorisation instead. planning_hash, by contrast, must react: C6 evaluates
    the goal, so two such specs are genuinely different planning instances.
    canonical.py has this test at tests/test_canonical.py:100
    (test_the_goal_splits_planning_identity_but_not_the_split_key);
    identity.py had no equivalent until now."""
    same_properties = (Never(frozenset({"error"})),)
    a = Spec(fsm=_TRIANGLE, properties=same_properties, goal=Reach(frozenset({"busy"}), 2))
    b = Spec(fsm=_TRIANGLE_TWIN, properties=same_properties, goal=Reach(frozenset({"idle"}), 1))
    assert identity.fsm_hash(a.fsm) == identity.fsm_hash(b.fsm)
    assert identity.safety_hash(a) == identity.safety_hash(b)  # anti-leak invariant
    assert identity.planning_hash(a) != identity.planning_hash(b)


def test_fsm_hash_changes_when_a_transition_target_changes() -> None:
    """Retargeting one edge changes the dynamics. States keep distinct labels
    (idle/busy/error) so the change cannot be absorbed by any relabelling --
    if this assertion failed, fsm_hash would be blind to real dynamics changes."""
    changed = FSM(
        n_states=3,
        transitions={(0, "tick"): 1, (1, "tick"): 0, (2, "tick"): 0},  # (1, tick) retargeted 2 -> 0
        initial=0,
        labels=_TRIANGLE.labels,
    )
    assert identity.fsm_hash(_TRIANGLE) != identity.fsm_hash(changed)


def test_fsm_hash_changes_when_a_states_labels_change() -> None:
    """Changing what a state satisfies is a labelling change, not a relabelling
    of state ids -- must not be absorbed by the permutation search."""
    relabelled_props = FSM(
        n_states=3,
        transitions=_TRIANGLE.transitions,
        initial=0,
        labels={0: frozenset({"idle", "busy"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
    )
    assert identity.fsm_hash(_TRIANGLE) != identity.fsm_hash(relabelled_props)


def test_fsm_hash_changes_when_the_initial_state_changes() -> None:
    """Every state here carries a distinct label, so pinning a different
    physical state to slot 0 changes the L= prefix of every candidate string
    regardless of how the remaining states get permuted -- a genuinely
    structural change, not two indiscernible states trading identity."""
    reinitialised = FSM(
        n_states=_TRIANGLE.n_states,
        transitions=_TRIANGLE.transitions,
        initial=1,
        labels=_TRIANGLE.labels,
    )
    assert identity.fsm_hash(_TRIANGLE) != identity.fsm_hash(reinitialised)


def test_fsm_hash_is_deterministic() -> None:
    """Two calls on the same FSM must agree -- no hidden nondeterminism (e.g.
    dict/set iteration order) leaking into the canonicalisation."""
    assert identity.fsm_hash(_TRIANGLE) == identity.fsm_hash(_TRIANGLE)


# ---------------------------------------------------------------------------
# Block 3 -- invariance under relabelling, across all three families.
# ---------------------------------------------------------------------------


def test_hashes_are_relabelling_invariant_across_families() -> None:
    """fsm_hash, safety_hash and planning_hash must all be blind to which
    physical state ids a spec happens to use. If any of the three leaked
    state ids into its digest, splits keyed on it would separate two copies
    of the same spec into train and test. >=100 random relabellings across
    the three families, fixed seed for reproducibility."""
    rng = random.Random(_SEED)
    base_arbiter = arbiter(2, 4)
    base_handshake = handshake(4)
    base_counter = bounded_counter(5, 4)
    specs = [
        Spec(fsm=base_arbiter.fsm, properties=base_arbiter.properties, goal=Reach(frozenset({"grant0"}), 3)),
        Spec(fsm=base_handshake.fsm, properties=base_handshake.properties, goal=Reach(frozenset({"grant0"}), 3)),
        Spec(fsm=base_counter.fsm, properties=base_counter.properties, goal=Reach(frozenset({"idle"}), 3)),
    ]
    per_spec_trials = 40  # 3 families * 40 = 120 >= 100

    tested = 0
    for spec in specs:
        ref_fsm = identity.fsm_hash(spec.fsm)
        ref_safety = identity.safety_hash(spec)
        ref_planning = identity.planning_hash(spec)
        n = spec.fsm.n_states
        for _ in range(per_spec_trials):
            permutation = _random_permutation(rng, n)
            relabelled = relabel(spec, permutation)
            assert identity.fsm_hash(relabelled.fsm) == ref_fsm, permutation
            assert identity.safety_hash(relabelled) == ref_safety, permutation
            assert identity.planning_hash(relabelled) == ref_planning, permutation
            tested += 1

    assert tested >= 100, tested


# ---------------------------------------------------------------------------
# Block 4 -- identity.safety_hash / planning_hash induce the SAME PARTITION as
# the legacy canonical.py identity -- never the same string. The two modules
# serialise differently by construction (identity.py's docstring: neither may
# depend on the other), so a direct string/hash comparison would fail and
# "fixing" it by changing production code would be a real regression.
# ---------------------------------------------------------------------------


def _build_pool() -> list[Spec]:
    """Base specs across the three families' valid parametrisations, plus a
    fixed-seed batch of relabellings of each -- so the pool contains genuine
    duplicates (up to relabelling) as well as genuinely distinct specs, which
    is what makes the partition check non-trivial."""
    base_arbiter_2_4 = arbiter(2, 4)
    base_handshake_4 = handshake(4)
    base_counter_4_4 = bounded_counter(4, 4)
    base: list[Spec] = [
        arbiter(1, 4),
        base_arbiter_2_4,
        arbiter(2, 5),
        arbiter(2, 6),
        base_handshake_4,
        handshake(5),
        handshake(6),
        base_counter_4_4,
        bounded_counter(5, 4),
        bounded_counter(5, 5),
        # Goal-bearing variants, to exercise planning_hash's goal component too.
        Spec(fsm=base_arbiter_2_4.fsm, properties=base_arbiter_2_4.properties, goal=Reach(frozenset({"grant0"}), 3)),
        Spec(fsm=base_arbiter_2_4.fsm, properties=base_arbiter_2_4.properties, goal=Reach(frozenset({"grant1"}), 5)),
        Spec(fsm=base_handshake_4.fsm, properties=base_handshake_4.properties, goal=Reach(frozenset({"grant0"}), 3)),
        Spec(fsm=base_counter_4_4.fsm, properties=base_counter_4_4.properties, goal=Reach(frozenset({"idle"}), 3)),
    ]

    rng = random.Random(_SEED + 1)
    pool = list(base)
    for spec in base:
        for _ in range(2):
            permutation = _random_permutation(rng, spec.fsm.n_states)
            pool.append(relabel(spec, permutation))
    return pool


def _assert_same_partition(identity_hashes: list[str], canonical_hashes: list[str]) -> int:
    """For every pair (i, j): equal under `identity_hashes` iff equal under
    `canonical_hashes`. Returns the number of pairs actually checked, so the
    check's coverage is verifiable rather than asserted blind."""
    n = len(identity_hashes)
    pairs_checked = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_under_identity = identity_hashes[i] == identity_hashes[j]
            same_under_canonical = canonical_hashes[i] == canonical_hashes[j]
            assert same_under_identity == same_under_canonical, (i, j)
            pairs_checked += 1
    return pairs_checked


def _comparable_pool() -> list[Spec]:
    """`_build_pool()` restricted to specs whose FSM is **already minimal and
    fully reachable** -- the only specs on which the two identities are even
    asking the same question.

    `identity` reduces reachability and Moore-minimises before hashing;
    `canonical` does neither. On a machine with unreachable or mergeable
    states the two therefore describe different objects, and comparing their
    partitions would be comparing apples to oranges -- silently, since the
    comparison still *runs*. Concretely, `arbiter(1, 4)` declares 5 states of
    which only `{0, 1}` are reachable (with `n_clients=1` there is no `req1`,
    so the grant1/mutex/starvation states are structurally unreachable -- the
    same degeneracy that got this parametrisation excluded from the corpus
    entirely). It and its two relabellings are the 3 specs dropped here."""
    pool = [
        spec
        for spec in _build_pool()
        if len(identity.reachable_states(spec.fsm)) == spec.fsm.n_states
        and identity.minimal_state_count(spec.fsm) == spec.fsm.n_states
    ]
    assert len(pool) == 39, len(pool)  # 42 built, 3 dropped: arbiter(1, 4) x3
    return pool


def test_safety_hash_partition_matches_canonical() -> None:
    """identity.safety_hash and canonical.safety_hash must agree on which
    specs are the same verification problem, even though their digests never
    match as strings. Same-partition alone would also pass if both sides
    collapsed to all-singletons (e.g. a leaked state id), so the class count
    is pinned too: with this pool at this fixed seed, both sides must land
    on exactly 9 equivalence classes -- a hard-coded number on purpose, since
    the pool is deterministic and a moving count is exactly the regression
    this test exists to catch."""
    pool = _comparable_pool()
    assert len(pool) >= 30, len(pool)  # pool size floor, so the check below is non-trivial

    identity_hashes = [identity.safety_hash(s) for s in pool]
    canonical_hashes = [canonical.safety_hash(s) for s in pool]
    pairs_checked = _assert_same_partition(identity_hashes, canonical_hashes)
    assert pairs_checked == len(pool) * (len(pool) - 1) // 2
    assert len(set(identity_hashes)) == 9
    assert len(set(canonical_hashes)) == 9


def test_planning_hash_partition_matches_canonical() -> None:
    """Same partition-equality check, one identity level up: identity.planning_hash
    vs canonical.planning_hash, over a pool that includes goal-bearing specs.
    Class count pinned as in the safety_hash test above, for the same reason:
    with this pool at this fixed seed, both sides must land on exactly 13
    equivalence classes (more than the 9 for safety_hash, since the goal
    splits some of those classes further)."""
    pool = _comparable_pool()
    identity_hashes = [identity.planning_hash(s) for s in pool]
    canonical_hashes = [canonical.planning_hash(s) for s in pool]
    pairs_checked = _assert_same_partition(identity_hashes, canonical_hashes)
    assert pairs_checked == len(pool) * (len(pool) - 1) // 2
    assert len(set(identity_hashes)) == 13
    assert len(set(canonical_hashes)) == 13

"""Tier invariants (T1/T2/T3), positive sampling, determinism, and the
tier-vs-family invariant (OBJECTIFS.md §6, phase 1b): every family must be
able to construct every tier, so no tier is confounded with a single family.

For T2/T3 the invariant "all transitions legal" is checked directly with
`all_transitions_legal`, not merely inferred from `check()` returning a
non-transition verdict.
"""

from __future__ import annotations

import random

from constrained_trace_ebm.fsm import SINK, arbiter, bounded_counter, derive_states, handshake
from constrained_trace_ebm.oracle import all_transitions_legal, check
from constrained_trace_ebm.properties import Never, RespondWithin
from constrained_trace_ebm.search import min_hamming_repair
from constrained_trace_ebm.traces import (
    Record,
    build_dataset,
    corrupt_t1,
    corrupt_t2,
    corrupt_t3,
    repair_twin,
    sample_positive,
)

_FAMILY_SPECS = {
    "arbiter": arbiter(n_clients=2, k=4),
    "handshake": handshake(k=4),
    "bounded_counter": bounded_counter(n=5, k=4),
}
_SEEDS = (0, 1, 2)
_LENGTH = 16  # generous enough for every family's k=4 RespondWithin deadline


def test_positives_are_valid_for_every_family_and_several_seeds() -> None:
    for spec in _FAMILY_SPECS.values():
        for seed in _SEEDS:
            rng = random.Random(seed)
            trace = sample_positive(spec, _LENGTH, rng)
            verdict = check(spec, trace)
            assert verdict.valid, (spec, trace, verdict)


def test_t1_negatives_are_invalid_transitions_at_the_corrupted_index() -> None:
    for spec in _FAMILY_SPECS.values():
        for seed in _SEEDS:
            rng = random.Random(seed)
            base = sample_positive(spec, _LENGTH, rng)
            trace, idx = corrupt_t1(spec, base, rng)
            verdict = check(spec, trace)
            assert verdict.valid is False
            assert verdict.violated == "transition"
            assert verdict.violation_index == idx


def test_t1_corruption_changes_exactly_one_event_and_leaves_no_legal_suffix() -> None:
    """The redefined T1 (no re-simulated suffix, PLAN.md "Trace semantics"):
    the corrupted trace differs from its source at exactly one event
    position, and once the run hits the sink it never leaves -- there is no
    "arbitrary but valid landing state" that could have repaired the states
    independently of the events."""
    for spec in _FAMILY_SPECS.values():
        for seed in _SEEDS:
            rng = random.Random(seed)
            base = sample_positive(spec, _LENGTH, rng)
            trace, t = corrupt_t1(spec, base, rng)

            diffs = [i for i, (a, b) in enumerate(zip(base.events, trace.events)) if a != b]
            assert diffs == [t], (spec, base, trace, t)

            states = derive_states(spec.fsm, trace.events)
            assert states[t + 1] == SINK
            assert all(s == SINK for s in states[t + 1 :])

            verdict = check(spec, trace)
            assert verdict.violated == "transition"
            assert verdict.violation_index == t


def test_t2_negatives_have_all_legal_transitions_and_a_never_violation_in_every_family() -> None:
    for family, spec in _FAMILY_SPECS.items():
        for seed in _SEEDS:
            rng = random.Random(seed)
            base = sample_positive(spec, _LENGTH, rng)
            trace, idx = corrupt_t2(spec, base, rng)
            assert all_transitions_legal(spec.fsm, trace), family  # asserted directly, not via check()
            verdict = check(spec, trace)
            assert verdict.valid is False, family
            assert verdict.violated.startswith("never:"), family
            assert verdict.violation_index == idx, family


def test_t3_negatives_have_all_legal_transitions_no_forbidden_state_and_a_respond_violation_in_every_family() -> None:
    for family, spec in _FAMILY_SPECS.items():
        forbidden_props = [p.props for p in spec.properties if isinstance(p, Never)]
        for seed in _SEEDS:
            rng = random.Random(seed)
            base = sample_positive(spec, _LENGTH, rng)
            trace, idx = corrupt_t3(spec, base, rng)
            assert all_transitions_legal(spec.fsm, trace), family  # asserted directly, not via check()
            for state in derive_states(spec.fsm, trace.events):
                label = spec.fsm.labels.get(state, frozenset())
                assert not any(props <= label for props in forbidden_props), family
            verdict = check(spec, trace)
            assert verdict.valid is False, family
            # T3 = RespondWithin only (OBJECTIFS.md §6) -- never a "never:" or "transition" verdict.
            assert verdict.violated.startswith("respond:"), family


def test_t3_violation_index_can_differ_from_corrupted_index() -> None:
    """The localization subtlety from OBJECTIFS.md §5: T3's corrupted_index is
    the trigger step, but the oracle can only witness the violation at the
    deadline -- they are typically NOT the same index, in every family."""
    for spec in _FAMILY_SPECS.values():
        rng = random.Random(0)
        base = sample_positive(spec, _LENGTH, rng)
        trace, idx = corrupt_t3(spec, base, rng)
        verdict = check(spec, trace)
        assert verdict.violation_index != idx


def test_every_family_has_a_legal_trace_violating_each_of_its_own_properties() -> None:
    """Permissive/restrictive invariant, stated per-property: for every family
    and every property it declares, some legal trace violates it. T2/T3
    generation already proves this constructively; this test makes the claim
    explicit and independent of the generator."""
    for family, spec in _FAMILY_SPECS.items():
        for prop in spec.properties:
            rng = random.Random(0)
            base = sample_positive(spec, _LENGTH, rng)
            if isinstance(prop, Never):
                corrupt_t2(spec, base, rng)
            elif isinstance(prop, RespondWithin):
                corrupt_t3(spec, base, rng)
            else:  # pragma: no cover -- no family attaches NextImplies (see fsm.py)
                raise AssertionError(f"unexpected property class on {family}: {prop}")


# ---------------------------------------------------------------------------
# Determinism and dataset-level invariants.
# ---------------------------------------------------------------------------


def test_build_dataset_same_seed_gives_identical_records() -> None:
    records1, stats1 = build_dataset(seed=0, n_per_tier=6, length=_LENGTH)
    records2, stats2 = build_dataset(seed=0, n_per_tier=6, length=_LENGTH)
    assert records1 == records2
    assert stats1 == stats2


def test_build_dataset_different_seeds_give_different_records() -> None:
    records1, _ = build_dataset(seed=0, n_per_tier=6, length=_LENGTH)
    records2, _ = build_dataset(seed=1, n_per_tier=6, length=_LENGTH)
    assert records1 != records2


def test_build_dataset_composition_matches_docstring() -> None:
    """PLAN.md "Data and ground truth": 3n easy positives, and every tier
    (T1, T2, T3 alike) now paired -- n negative + n twin per tier, balanced
    1:1 -- since T1 gained a twin (its own base trajectory) and T2/T3's twins
    come from `repair_twin` instead of an independent sample. At this seed
    every tier's quota is fully met (no unpairable shortfall), so counts are
    exact; a seed where `repair_twin` cannot find enough distance-1 repairs
    within `max_attempts_per_record` would report `n_t2/n_t3 < n` instead --
    `DatasetStats.unpairable` is what explains a shortfall, tested separately."""
    n = 9
    records, stats = build_dataset(seed=3, n_per_tier=n, length=_LENGTH)
    assert stats.n_t1 == n
    assert stats.n_t2 == n  # negatives only -- twins are label=1, excluded from this count
    assert stats.n_t3 == n
    assert stats.n_positive == 3 * n
    assert len(records) == 9 * n  # 3n easy + 2n t1 + 2n t2 + 2n t3 (every tier now paired)

    def _tier_counts(tier: str) -> tuple[int, int]:
        pos = sum(1 for r in records if r.tier == tier and r.label == 1)
        neg = sum(1 for r in records if r.tier == tier and r.label == 0)
        return pos, neg

    assert _tier_counts("pos") == (3 * n, 0)
    assert _tier_counts("t1") == (n, n)  # now paired: twins balance the negatives 1:1
    assert _tier_counts("t2") == (n, n)
    assert _tier_counts("t3") == (n, n)


def test_build_dataset_t1_is_paired_with_its_own_base_trajectory() -> None:
    """PLAN.md: "Each T1 corruption is paired with its own original legal
    trajectory". `corrupt_t1` already produces a Hamming-distance-1
    corruption of a legal base, so the base itself satisfies the coupling
    contract -- no search needed, unlike T2/T3's `repair_twin`."""
    records, _ = build_dataset(seed=0, n_per_tier=6, length=_LENGTH)
    t1_records = [r for r in records if r.tier == "t1"]
    assert t1_records
    assert all(r.regime == "matched" and r.pair_id is not None for r in t1_records)

    by_pair: dict[int, list[Record]] = {}
    for r in t1_records:
        by_pair.setdefault(r.pair_id, []).append(r)
    for members in by_pair.values():
        assert len(members) == 2
        neg = next(r for r in members if r.label == 0)
        twin = next(r for r in members if r.label == 1)
        assert check(neg.spec, neg.trace).valid is False
        assert check(twin.spec, twin.trace).valid is True
        diffs = [i for i, (a, b) in enumerate(zip(neg.trace.events, twin.trace.events)) if a != b]
        assert diffs == [neg.corrupted_index]  # the corrupted step is the sole difference


def test_build_dataset_stratifies_every_tier_over_every_family() -> None:
    """The confound the coordinator flagged: no tier should map to a single
    family. Every (tier, family) cell of the cross-table must be non-empty."""
    _, stats = build_dataset(seed=4, n_per_tier=9, length=_LENGTH)
    for tier in ("pos", "t1", "t2", "t3"):
        for family in ("arbiter", "handshake", "bounded_counter"):
            assert stats.cross_table.get((tier, family), 0) > 0, (tier, family)


# ---------------------------------------------------------------------------
# Matched (counterfactual) positive twins (OBJECTIFS.md §6, phase 1c): every
# T2/T3 negative gets a twin from the *same* steering procedure so a model
# cannot separate them by a generation artifact, only by the deadline
# arithmetic / last transition that is the actual property being measured.
# ---------------------------------------------------------------------------


def test_repair_twin_is_valid_and_hamming_distance_1_in_every_family() -> None:
    """`repair_twin`'s core contract (PLAN.md coupling contract, PROTOCOL.md
    §6.3): the twin it returns, when not `None`, is oracle-valid and differs
    from the negative at exactly one event."""
    for family, spec in _FAMILY_SPECS.items():
        for seed in _SEEDS:
            rng = random.Random(seed)
            base = sample_positive(spec, _LENGTH, rng)
            for corrupt in (corrupt_t2, corrupt_t3):
                negative, _idx = corrupt(spec, base, rng)
                twin = repair_twin(spec, negative, rng)
                if twin is None:
                    continue  # the negative had no distance-1 repair -- a legitimate outcome
                assert check(spec, twin).valid, (family, negative, twin)
                diffs = [i for i, (a, b) in enumerate(zip(negative.events, twin.events)) if a != b]
                assert len(diffs) == 1, (family, negative, twin, diffs)


def test_repair_twin_agrees_with_min_hamming_repair_on_existence() -> None:
    """`repair_twin` returns `None` iff `min_hamming_repair`'s exact optimum is
    not 1 -- the pre-filter must never disagree with the exact search it
    filters against."""
    for family, spec in _FAMILY_SPECS.items():
        rng = random.Random(0)
        base = sample_positive(spec, _LENGTH, rng)
        for corrupt in (corrupt_t2, corrupt_t3):
            negative, _idx = corrupt(spec, base, rng)
            optimum = min_hamming_repair(spec, negative.events)
            twin = repair_twin(spec, negative, rng)
            exists = optimum is not None and optimum[1] == 1
            assert (twin is not None) == exists, (family, negative, optimum, twin)


def test_build_dataset_pairing_integrity() -> None:
    """Every pair_id appears exactly twice: one valid, one invalid, same
    family/tier/length/target_property_id, and event-level Hamming distance
    exactly 1 -- the full counterfactual coupling contract (PLAN.md), not just
    "both individually valid/invalid". The old distribution-matching-only leak
    diagnostic (`_T2_LEAK_TOLERANCE`/`_T3_LEAK_TOLERANCE`) is superseded by
    this exact, oracle-re-derived contract and by `audit.py`'s PROTOCOL.md
    §4.5 decoy-balance statistics -- an exact Hamming-1 guarantee makes a
    tolerance-based distributional proxy unnecessary."""
    records, _ = build_dataset(seed=5, n_per_tier=12, length=_LENGTH)
    paired = [r for r in records if r.pair_id is not None]
    by_pair: dict[int, list[Record]] = {}
    for r in paired:
        by_pair.setdefault(r.pair_id, []).append(r)
    assert by_pair  # matched pairs actually exist
    for pair_id, members in by_pair.items():
        assert len(members) == 2, (pair_id, members)
        a, b = members
        neg, twin = (a, b) if a.label == 0 else (b, a)
        assert {a.label, b.label} == {0, 1}, pair_id
        assert a.tier == b.tier, pair_id
        assert a.family == b.family, pair_id
        assert len(a.trace.events) == len(b.trace.events), pair_id
        assert a.regime == b.regime == "matched", pair_id
        assert neg.target_property_id == twin.target_property_id, pair_id
        assert neg.target_property_id is not None, pair_id
        diffs = [i for i, (x, y) in enumerate(zip(neg.trace.events, twin.trace.events)) if x != y]
        assert len(diffs) == 1, (pair_id, diffs)
        assert check(neg.spec, neg.trace).valid is False, pair_id
        assert check(twin.spec, twin.trace).valid is True, pair_id

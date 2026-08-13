"""Tests for `constrained_trace_ebm.pairs` -- R3.2b (pair contract) and R3.2c
(L1-relabelled prefixes).

The load-bearing test here is `test_no_prefix_inherits_its_parent_label`: it is
the one that would fail if prefixes were labelled by inheritance rather than by
re-checking with L1, and inheritance is both the obvious implementation and a
silently wrong one.
"""

from __future__ import annotations

import time
from collections import Counter

import pytest

from constrained_trace_ebm import dataset, pairs
from constrained_trace_ebm.fsm import Trace
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.validate import ValidationError


@pytest.fixture(scope="module")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


@pytest.fixture(scope="module")
def fit_sample(corpus: dataset.FrozenCorpus) -> tuple[dataset.PairRecord, ...]:
    """A deterministic 300-parent slice spanning all three tiers -- big enough
    for the independent-recheck test to mean something, small enough to stay
    targeted."""
    return tuple(sorted(corpus.pairs_for_tuning_split("fit"), key=lambda p: p.pair_hash)[:300])


def test_zero_length_truncation_raises(corpus: dataset.FrozenCorpus) -> None:
    pair = corpus.pairs[0]
    empty = dataset.PairRecord(
        pair_hash=pair.pair_hash,
        fsm_hash=pair.fsm_hash,
        spec_id=pair.spec_id,
        tier=pair.tier,
        horizon=pair.horizon,
        witness_index=pair.witness_index,
        split=pair.split,
        tuning_split=pair.tuning_split,
        positive=(),
        negative=(),
        spec=pair.spec,
        near_cluster_id=pair.near_cluster_id,
    )
    with pytest.raises(ValidationError, match="zero-length truncation is forbidden"):
        pairs.prefixes(empty)


def test_no_prefix_inherits_its_parent_label(fit_sample) -> None:
    """R3.2c. For a T3 parent, every prefix strictly before the witness must be
    re-labelled **valid** -- the deadline has not passed yet -- so the shortest
    kept length is exactly `witness_index + 1`. Inheriting the parent's label
    would keep prefixes from length 1 and the assertion below would fail on
    every T3 row."""
    t3 = [p for p in fit_sample if p.tier == "t3"]
    assert t3, "sample carries no T3 parents"

    flips_before_witness = 0
    for parent in t3:
        produced = pairs.prefixes(parent)
        assert produced, parent.pair_hash
        shortest = min(e.length for e in produced)
        assert shortest == parent.witness_index + 1, (
            f"{parent.pair_hash}: shortest kept prefix is {shortest}, expected witness_index+1 = "
            f"{parent.witness_index + 1}"
        )
        # The prefix one step shorter exists and L1 calls it valid -- stated
        # directly rather than inferred from its absence.
        if parent.witness_index >= 1:
            before = parent.negative[: parent.witness_index]
            assert check(parent.spec, Trace(events=before)).valid, parent.pair_hash
            flips_before_witness += 1
    assert flips_before_witness > 0
    print(f"\nT3 parents with a measured invalid->valid flip before the witness: {flips_before_witness}/{len(t3)}")


def test_trigger_is_not_confused_with_witness(fit_sample) -> None:
    """The T3 negative's full-length `Verdict.violation_index` is the **witness**
    and must equal the corpus's stored `witness_index`. `corrupted_index`
    elsewhere in the repo holds the *trigger*; scoring against it would be
    self-consistent and wrong."""
    confusions = 0
    checked = 0
    for parent in (p for p in fit_sample if p.tier == "t3"):
        verdict = check(parent.spec, Trace(events=parent.negative))
        assert not verdict.valid, parent.pair_hash
        checked += 1
        if verdict.violation_index != parent.witness_index:
            confusions += 1
    assert confusions == 0, f"{confusions}/{checked} T3 negatives disagree with their stored witness_index"
    print(f"\ntrigger/witness confusions: {confusions}/{checked}")


def test_every_prefix_label_matches_a_fresh_oracle_call(fit_sample) -> None:
    """Recomputed independently rather than trusting the builder's stored
    verdicts -- a builder that cached a stale verdict would pass every other
    test in this file."""
    mismatches = 0
    checked = 0
    for parent in fit_sample:
        for example in pairs.prefixes(parent):
            pos = check(parent.spec, Trace(events=example.positive))
            neg = check(parent.spec, Trace(events=example.negative))
            checked += 1
            if not (pos.valid and not neg.valid):
                mismatches += 1
            if pos.violation_index != example.positive_violation_index:
                mismatches += 1
            if neg.violation_index != example.negative_violation_index:
                mismatches += 1
    assert mismatches == 0, f"{mismatches} label mismatches over {checked} prefixes"
    print(f"\nprefixes independently re-checked: {checked}, mismatches: {mismatches}")


def test_prefix_pairs_stay_inside_one_spec_horizon_and_regime(corpus: dataset.FrozenCorpus) -> None:
    """PROTOCOL.md §4.1: cross-spec energies are not comparable, so a single
    leaked cross-spec pair corrupts the objective silently. Checked over the
    whole fit split, not a sample."""
    t0 = time.time()
    built = pairs.build_training_pairs(corpus, "fit")
    elapsed = time.time() - t0

    parents = {e.parent_pair_hash for e in built}
    by_parent: dict[str, set] = {}
    for example in built:
        by_parent.setdefault(example.parent_pair_hash, set()).add(
            (example.spec_id, example.horizon, example.regime)
        )
    assert all(len(v) == 1 for v in by_parent.values())
    assert {e.regime for e in built} == {"matched"}

    summary = pairs.summarise_prefixes(built, len(corpus.pairs_for_tuning_split("fit")))
    print(f"\nfit prefix build: {elapsed:.1f}s  {summary}")
    assert summary["prefix_pairs"] > 0
    assert summary["length_min"] >= 1  # zero-length is impossible by construction
    assert len(parents) <= summary["parent_pairs"]


def test_build_is_deterministic(corpus: dataset.FrozenCorpus) -> None:
    first = pairs.build_training_pairs(corpus, "dev")
    second = pairs.build_training_pairs(corpus, "dev")
    assert first == second
    keys = [(e.parent_pair_hash, e.length) for e in first]
    assert keys == sorted(keys)


def test_audit_pairs_on_the_real_corpus(corpus: dataset.FrozenCorpus) -> None:
    """R3.2b's measured counts over every frozen pair."""
    report = pairs.audit_pairs(corpus.pairs)
    print(f"\naudit_pairs: {report}")

    assert report["pairs"] == 36112
    assert report["hamming_histogram"] == {"1": 36112}
    assert report["member_length_mismatch"] == 0
    assert report["length_vs_horizon_mismatch"] == 0
    assert report["regimes"] == {"matched": 36112}
    assert report["positives_oracle_valid"] == 36112
    assert report["negatives_oracle_invalid"] == 36112
    assert report["cross_spec_comparisons"] == 0


def test_prefix_tier_composition_is_reported(fit_sample) -> None:
    """Not a threshold -- a recorded shape. If prefix expansion ever became
    wildly tier-dependent, the training set would silently reweight the tiers
    and C1's per-tier cells would stop meaning what they say."""
    built = [e for parent in fit_sample for e in pairs.prefixes(parent)]
    parents = Counter(p.tier for p in fit_sample)
    produced = Counter(e.tier for e in built)
    ratios = {tier: round(produced[tier] / parents[tier], 2) for tier in sorted(parents)}
    print(f"\nprefix expansion per tier: {ratios} (parents {dict(parents)})")
    assert set(produced) == set(parents)

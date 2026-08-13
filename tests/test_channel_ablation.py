"""Tests for `constrained_trace_ebm.channel_ablation` -- the R-c dynamic-
channel permutation ablation (`docs/attribution-prereg.md` §1).

Fast and targeted, mirroring `tests/test_ablation.py`: `run_channel_ablation`
itself (which loads the three frozen `global` checkpoints and re-scores
~175k forward passes) is exercised by hand, not by this suite. These tests
cover the derangement, the input-construction contract (the core
correctness property of the whole experiment -- permuting an arm changes
ONLY its intended tensors), the donor-shared-across-sides property, and the
two frozen classifiers, all against the real corpus (~1.5s to load and build
full-length `test_structural` pairs, once for the whole session) with no
model involved.
"""

from __future__ import annotations

import pytest
import torch

from constrained_trace_ebm import channel_ablation, dataset, evaluation, train
from constrained_trace_ebm.features import encode_spec, hard_state_marginal


@pytest.fixture(scope="session")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


@pytest.fixture(scope="session")
def examples(corpus: dataset.FrozenCorpus) -> list:
    test_pairs = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    return [evaluation._full_length_pair(p) for p in test_pairs]


@pytest.fixture(scope="session")
def by_hash(examples: list) -> dict:
    return {e.parent_pair_hash: e for e in examples}


@pytest.fixture(scope="session")
def ordered_by_horizon(examples: list) -> dict:
    return channel_ablation._pair_hashes_by_horizon(examples)


@pytest.fixture(scope="session")
def permutations(ordered_by_horizon: dict) -> dict:
    return channel_ablation._build_permutations(ordered_by_horizon)


@pytest.fixture(scope="session")
def donor_of(by_hash: dict, ordered_by_horizon: dict, permutations: dict) -> dict:
    return channel_ablation._donor_mapping(by_hash, ordered_by_horizon, permutations)


@pytest.fixture(scope="session")
def identity_of(by_hash: dict) -> dict:
    return {h: by_hash[h] for h in by_hash}


@pytest.fixture(scope="session")
def cache(corpus: dataset.FrozenCorpus) -> train.FeatureCache:
    return train.FeatureCache(corpus)


@pytest.fixture(scope="session")
def distinct_donor_row(examples: list, donor_of: dict, corpus: dataset.FrozenCorpus):
    """A row whose derangement-assigned donor genuinely differs in the
    dynamics encoding (transitions, labels) AND the property encoding
    (properties), so tests asserting a permuted tensor "changes" are
    checking a real change on real corpus data -- not hoping a randomly
    picked row happens to show one. A donor sharing the row's own FSM root
    (measured: ~1.6% of rows), or one that coincidentally has identical
    properties, is possible and must not silently pass a change assertion.
    """
    for e in examples:
        donor = donor_of[e.parent_pair_hash]
        if donor.fsm_hash == e.fsm_hash:
            continue
        row_feats = encode_spec(corpus.specs[e.spec_id].spec)
        donor_feats = encode_spec(corpus.specs[donor.spec_id].spec)
        if (
            not torch.equal(row_feats.transitions, donor_feats.transitions)
            and not torch.equal(row_feats.labels, donor_feats.labels)
            and not torch.equal(row_feats.properties, donor_feats.properties)
        ):
            return e
    pytest.fail("no test_structural example found whose donor differs in both dynamics and property encoding")


# ---------------------------------------------------------------------------
# The derangement: per-horizon, no fixed point, deterministic.
# ---------------------------------------------------------------------------


def test_permutations_cover_every_horizon(ordered_by_horizon: dict, permutations: dict) -> None:
    assert set(permutations) == set(ordered_by_horizon)
    assert set(permutations) == {14, 22, 30}  # the corpus's own three horizons, measured


def test_permutations_are_derangements(ordered_by_horizon: dict, permutations: dict) -> None:
    for horizon, sigma in permutations.items():
        n = len(ordered_by_horizon[horizon])
        assert len(sigma) == n
        assert sorted(sigma) == list(range(n))  # a genuine permutation of range(n)
        assert all(sigma[i] != i for i in range(n))  # no fixed point anywhere


def test_permutations_are_deterministic(ordered_by_horizon: dict) -> None:
    first = channel_ablation._build_permutations(ordered_by_horizon)
    second = channel_ablation._build_permutations(ordered_by_horizon)
    assert first == second


# ---------------------------------------------------------------------------
# Donor mapping: horizon-sharing, no fixed point, injective per horizon.
# ---------------------------------------------------------------------------


def test_donor_shares_horizon_and_has_no_fixed_point(by_hash: dict, donor_of: dict) -> None:
    for h, donor in donor_of.items():
        row = by_hash[h]
        assert donor.horizon == row.horizon
        assert donor.parent_pair_hash != h


def test_donor_mapping_is_injective_within_each_horizon(by_hash: dict, donor_of: dict) -> None:
    by_horizon: dict[int, list[str]] = {}
    for h, e in by_hash.items():
        by_horizon.setdefault(e.horizon, []).append(h)
    for horizon, hashes in by_horizon.items():
        donors = {donor_of[h].parent_pair_hash for h in hashes}
        assert len(donors) == len(hashes)


# ---------------------------------------------------------------------------
# The core correctness property: each arm changes ONLY its intended
# tensors. This is the core correctness property of the whole experiment.
# ---------------------------------------------------------------------------


def test_trace_never_permuted_in_any_arm(
    cache: train.FeatureCache, identity_of: dict, donor_of: dict, distinct_donor_row
) -> None:
    row = distinct_donor_row
    arm_sources = {
        "dynamics": (donor_of, identity_of),
        "property": (identity_of, donor_of),
        "both": (donor_of, donor_of),
    }
    for side in ("positive", "negative"):
        unpermuted = channel_ablation._stack_channels(cache, [row], side, identity_of, identity_of)
        for dyn_of, prop_of in arm_sources.values():
            permuted = channel_ablation._stack_channels(cache, [row], side, dyn_of, prop_of)
            assert torch.equal(unpermuted["event_dist"], permuted["event_dist"])
            assert torch.equal(unpermuted["step_mask"], permuted["step_mask"])


def test_identity_arm_matches_trains_own_global_stack(
    cache: train.FeatureCache, identity_of: dict, examples: list
) -> None:
    """`_stack_channels` with the identity mapping on both channels must
    reproduce `train._stack(cache, batch, side, "global")` bit for bit --
    the unit-level foundation of the `identity` arm's hard gate against
    `results/detection.csv`."""
    row = examples[0]
    for side in ("positive", "negative"):
        ours = channel_ablation._stack_channels(cache, [row], side, identity_of, identity_of)
        native = train._stack(cache, [row], side, "global")
        assert set(ours) == set(native)
        for key in ours:
            assert torch.equal(ours[key], native[key]), f"{key} diverges from train._stack's 'global' branch"


def test_dynamics_arm_changes_only_dynamics_channel(
    cache: train.FeatureCache, identity_of: dict, donor_of: dict, distinct_donor_row
) -> None:
    row = distinct_donor_row
    for side in ("positive", "negative"):
        unpermuted = channel_ablation._stack_channels(cache, [row], side, identity_of, identity_of)
        permuted = channel_ablation._stack_channels(cache, [row], side, donor_of, identity_of)

        assert torch.equal(unpermuted["spec_properties"], permuted["spec_properties"])
        assert torch.equal(unpermuted["slot_mask"], permuted["slot_mask"])

        assert not torch.equal(unpermuted["state_marginal"], permuted["state_marginal"])
        assert not torch.equal(unpermuted["spec_transitions"], permuted["spec_transitions"])
        assert not torch.equal(unpermuted["spec_labels"], permuted["spec_labels"])


def test_property_arm_changes_only_property_channel(
    cache: train.FeatureCache, identity_of: dict, donor_of: dict, distinct_donor_row
) -> None:
    row = distinct_donor_row
    for side in ("positive", "negative"):
        unpermuted = channel_ablation._stack_channels(cache, [row], side, identity_of, identity_of)
        permuted = channel_ablation._stack_channels(cache, [row], side, identity_of, donor_of)

        assert torch.equal(unpermuted["state_marginal"], permuted["state_marginal"])
        assert torch.equal(unpermuted["spec_transitions"], permuted["spec_transitions"])
        assert torch.equal(unpermuted["spec_labels"], permuted["spec_labels"])

        assert not torch.equal(unpermuted["spec_properties"], permuted["spec_properties"])


def test_both_arm_changes_both_channel_groups(
    cache: train.FeatureCache, identity_of: dict, donor_of: dict, distinct_donor_row
) -> None:
    row = distinct_donor_row
    for side in ("positive", "negative"):
        unpermuted = channel_ablation._stack_channels(cache, [row], side, identity_of, identity_of)
        permuted = channel_ablation._stack_channels(cache, [row], side, donor_of, donor_of)

        assert not torch.equal(unpermuted["state_marginal"], permuted["state_marginal"])
        assert not torch.equal(unpermuted["spec_transitions"], permuted["spec_transitions"])
        assert not torch.equal(unpermuted["spec_labels"], permuted["spec_labels"])
        assert not torch.equal(unpermuted["spec_properties"], permuted["spec_properties"])


# ---------------------------------------------------------------------------
# The donor for a row is the same donor for its positive and negative
# member -- never two independently-drawn donors for the two sides.
# ---------------------------------------------------------------------------


def test_donor_supplies_positive_and_negative_from_the_same_donor_pair(
    cache: train.FeatureCache, donor_of: dict, distinct_donor_row, corpus: dataset.FrozenCorpus
) -> None:
    row = distinct_donor_row
    donor = donor_of[row.parent_pair_hash]

    pos_inputs = channel_ablation._stack_channels(cache, [row], "positive", donor_of, donor_of)
    neg_inputs = channel_ablation._stack_channels(cache, [row], "negative", donor_of, donor_of)

    # spec_transitions/spec_properties never depend on side, so if two
    # different donors had somehow been used for the two sides they would
    # not generally coincide -- they must, and do, because donor_of has one
    # entry per row, looked up identically regardless of side.
    assert torch.equal(pos_inputs["spec_transitions"], neg_inputs["spec_transitions"])
    assert torch.equal(pos_inputs["spec_properties"], neg_inputs["spec_properties"])

    # and the marginal is genuinely side-specific: positive draws the
    # donor's OWN positive trace, negative the donor's OWN negative trace --
    # both under the SAME donor spec/FSM.
    donor_spec = corpus.specs[donor.spec_id].spec
    expected_pos_marginal = hard_state_marginal(donor_spec.fsm, donor.positive)
    expected_neg_marginal = hard_state_marginal(donor_spec.fsm, donor.negative)
    assert torch.equal(pos_inputs["state_marginal"][0], expected_pos_marginal)
    assert torch.equal(neg_inputs["state_marginal"][0], expected_neg_marginal)
    assert not torch.equal(expected_pos_marginal, expected_neg_marginal)


# ---------------------------------------------------------------------------
# The frozen per-arm band classifier -- both boundary values of each band.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "median,expected",
    [
        (channel_ablation.SURVIVES_AT, "survives"),  # lower boundary, inclusive
        (channel_ablation.SURVIVES_AT + 0.05, "survives"),
        (channel_ablation.COLLAPSES_AT, "collapses"),  # upper boundary, inclusive
        (channel_ablation.COLLAPSES_AT - 0.05, "collapses"),
        (channel_ablation.SURVIVES_AT - 1e-9, "partial"),  # just under the survives floor
        (channel_ablation.COLLAPSES_AT + 1e-9, "partial"),  # just over the collapses ceiling
        (0.6, "partial"),
    ],
)
def test_classify_arm_boundaries(median: float, expected: str) -> None:
    assert channel_ablation._classify_arm(median) == expected


# ---------------------------------------------------------------------------
# The frozen overall-reading classifier -- hand-built per-arm verdicts
# mapped to each of the four readings.
# ---------------------------------------------------------------------------


def _verdicts(dynamics: str, property_: str, both: str, identity: str = "survives") -> dict[str, str]:
    return {"identity": identity, "dynamics": dynamics, "property": property_, "both": both}


def test_classify_reading_shortcut_confirmed() -> None:
    verdicts = _verdicts(dynamics="collapses", property_="survives", both="collapses")
    reading, matched = channel_ablation._classify_reading(verdicts)
    assert reading == channel_ablation.SHORTCUT_CONFIRMED
    assert matched == [channel_ablation.SHORTCUT_CONFIRMED]


def test_classify_reading_not_a_dynamics_scorer() -> None:
    verdicts = _verdicts(dynamics="survives", property_="collapses", both="collapses")
    reading, matched = channel_ablation._classify_reading(verdicts)
    assert reading == channel_ablation.NOT_A_DYNAMICS_SCORER
    assert matched == [channel_ablation.NOT_A_DYNAMICS_SCORER]


def test_classify_reading_corpus_artefact_condition_is_matched_but_shadowed() -> None:
    """`CORPUS_ARTEFACT`'s own condition ("dynamics, property and both all
    survive") is true here, but it is a strict subset of
    `NOT_A_DYNAMICS_SCORER`'s ("dynamics survives"), which is checked first
    in the pre-registration's frozen listed order and therefore wins as
    `reading`. `CORPUS_ARTEFACT` can only ever surface in
    `reading_branches_matched` -- see `_classify_reading`'s docstring."""
    verdicts = _verdicts(dynamics="survives", property_="survives", both="survives")
    reading, matched = channel_ablation._classify_reading(verdicts)
    assert reading == channel_ablation.NOT_A_DYNAMICS_SCORER
    assert matched == [channel_ablation.NOT_A_DYNAMICS_SCORER, channel_ablation.CORPUS_ARTEFACT]


def test_classify_reading_partial_when_nothing_matches() -> None:
    verdicts = _verdicts(dynamics="partial", property_="partial", both="partial")
    reading, matched = channel_ablation._classify_reading(verdicts)
    assert reading == channel_ablation.PARTIAL
    assert matched == [channel_ablation.PARTIAL]


def test_classify_reading_partial_when_dynamics_collapses_but_property_does_not_survive() -> None:
    # shortcut-confirmed requires BOTH dynamics collapses AND property
    # survives -- dynamics collapsing alone is not enough.
    verdicts = _verdicts(dynamics="collapses", property_="partial", both="collapses")
    reading, matched = channel_ablation._classify_reading(verdicts)
    assert reading == channel_ablation.PARTIAL
    assert matched == [channel_ablation.PARTIAL]

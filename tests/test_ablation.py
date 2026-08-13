"""Tests for `constrained_trace_ebm.ablation` -- the attribution ablation on
the already-measured C1-int registry.

Fast and targeted: no retraining, no checkpoint loading. `run_ablation`
itself (which loads the three frozen `global` checkpoints and re-scores 360
forward passes) is exercised by hand, not by this suite; these tests cover
the permutation, the input-construction contract (the core correctness
property of the whole ablation -- permuting changes ONLY the property
channel), and the frozen band classifier, all of which run against the real
corpus (`~3s` to load, once for the whole session) with no model involved.
"""

from __future__ import annotations

import pytest
import torch

from constrained_trace_ebm import ablation, dataset, evaluation
from constrained_trace_ebm.features import encode_spec


@pytest.fixture(scope="session")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


# ---------------------------------------------------------------------------
# The permutation: a derangement, deterministic.
# ---------------------------------------------------------------------------


def test_permutation_is_a_derangement() -> None:
    sigma = ablation._build_permutation()
    assert len(sigma) == 30
    assert sorted(sigma) == list(range(30))  # a genuine permutation of range(30)
    assert all(sigma[i] != i for i in range(30))  # no fixed point anywhere


def test_permutation_is_deterministic() -> None:
    assert ablation._build_permutation() == ablation._build_permutation()


# ---------------------------------------------------------------------------
# Ordering: index i <-> "intNN", the same convention the original
# intervention.csv already uses -- the CSV join (cells_changed,
# energies_changed) depends entirely on this agreeing.
# ---------------------------------------------------------------------------


def test_ordered_quadruples_matches_root_id_convention(corpus: dataset.FrozenCorpus) -> None:
    ordered = ablation._ordered_quadruples(corpus.registry)
    root_id_by_hash = evaluation._intervention_root_ids(corpus.registry)
    assert len(ordered) == 30
    for i, q in enumerate(ordered):
        assert root_id_by_hash[q.fsm_hash] == f"int{i:02d}"


# ---------------------------------------------------------------------------
# The core correctness property: permuting changes ONLY spec_properties and
# slot_mask, nothing else -- checked on real registry rows.
# ---------------------------------------------------------------------------


def test_permuted_inputs_change_only_properties_and_slot_mask(corpus: dataset.FrozenCorpus) -> None:
    ordered = ablation._ordered_quadruples(corpus.registry)
    sigma = ablation._build_permutation()
    i = 0
    row = ordered[i]
    donor = ordered[sigma[i]]
    assert donor is not row  # guaranteed by the derangement (sigma[i] != i)

    unpermuted = ablation._model_inputs(row.spec_a, row.spec_a, row.x)
    permuted = ablation._model_inputs(row.spec_a, donor.spec_a, row.x)

    for key in ("event_dist", "step_mask", "state_marginal", "spec_transitions", "spec_labels"):
        assert torch.equal(unpermuted[key], permuted[key]), f"{key} must not change under permutation"

    donor_feats = encode_spec(donor.spec_a)
    assert torch.equal(permuted["spec_properties"], donor_feats.properties.unsqueeze(0))
    assert torch.equal(permuted["slot_mask"], donor_feats.slot_mask.unsqueeze(0))
    # and it is a real change, not a vacuous permutation of identical data
    assert not torch.equal(permuted["spec_properties"], unpermuted["spec_properties"])


def test_donor_supplies_both_a_and_b_sides_from_the_same_row(corpus: dataset.FrozenCorpus) -> None:
    ordered = ablation._ordered_quadruples(corpus.registry)
    sigma = ablation._build_permutation()
    i = 0
    row = ordered[i]
    donor = ordered[sigma[i]]

    built = ablation._build_row_inputs(row, donor)

    donor_a_feats = encode_spec(donor.spec_a)
    donor_b_feats = encode_spec(donor.spec_b)
    # Both A-side energies (x and y) take spec_properties/slot_mask from
    # donor.spec_a, both B-side energies from donor.spec_b -- the donor
    # index used for the A side is the same one used for the B side (there
    # is only one `donor` argument), never two different donors.
    assert torch.equal(built["a_x"]["spec_properties"], donor_a_feats.properties.unsqueeze(0))
    assert torch.equal(built["a_y"]["spec_properties"], donor_a_feats.properties.unsqueeze(0))
    assert torch.equal(built["b_x"]["spec_properties"], donor_b_feats.properties.unsqueeze(0))
    assert torch.equal(built["b_y"]["spec_properties"], donor_b_feats.properties.unsqueeze(0))
    assert torch.equal(built["a_x"]["slot_mask"], donor_a_feats.slot_mask.unsqueeze(0))
    assert torch.equal(built["b_x"]["slot_mask"], donor_b_feats.slot_mask.unsqueeze(0))
    # Sanity: not vacuously true regardless of which donor is passed in --
    # row's OWN properties differ from the donor's.
    row_a_feats = encode_spec(row.spec_a)
    assert not torch.equal(built["a_x"]["spec_properties"], row_a_feats.properties.unsqueeze(0))


# ---------------------------------------------------------------------------
# The frozen band classifier -- both boundary values of each band.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flip_count,in_band", [(1, False), (2, True), (12, True), (13, False)])
def test_classify_flip_band_boundaries(flip_count: int, in_band: bool) -> None:
    # neither=6 is the observed value, safely inside NEITHER_BAND=(2, 10).
    reading = ablation._classify(flip_count, 6)
    assert reading == ("R-a" if in_band else "R-c")


@pytest.mark.parametrize("neither_count,in_band", [(1, False), (2, True), (10, True), (11, False)])
def test_classify_neither_band_boundaries(neither_count: int, in_band: bool) -> None:
    # flip=7 is the observed value, safely inside FLIP_BAND=(2, 12).
    reading = ablation._classify(7, neither_count)
    assert reading == ("R-a" if in_band else "R-c")


def test_classify_both_outside_band_is_r_b() -> None:
    assert ablation._classify(0, 0) == "R-b"
    assert ablation._classify(30, 30) == "R-b"


def test_classify_both_inside_band_is_r_a() -> None:
    assert ablation._classify(ablation.OBSERVED_FLIP_COUNT, ablation.OBSERVED_NEITHER_COUNT) == "R-a"


# ---------------------------------------------------------------------------
# delta: identically 0 when A and B energies are equal.
# ---------------------------------------------------------------------------


def test_delta_is_zero_when_a_and_b_energies_are_equal() -> None:
    # A strictly spec-blind energy would score a trace identically whether
    # scored as the A side or the B side of a row -- E_A(x)==E_B(x) and
    # E_A(y)==E_B(y) -- and delta must vanish exactly, not approximately.
    assert ablation._delta(energy_a_x=1.25, energy_a_y=-3.5, energy_b_x=1.25, energy_b_y=-3.5) == 0.0


def test_delta_is_nonzero_when_a_and_b_energies_differ() -> None:
    assert ablation._delta(energy_a_x=0.0, energy_a_y=1.0, energy_b_x=0.0, energy_b_y=0.0) == 1.0

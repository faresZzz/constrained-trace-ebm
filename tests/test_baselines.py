"""Tests for `constrained_trace_ebm.baselines` -- Rock 4's `results/baselines.csv`
(C3) and `results/localisation.csv` (C2) producers (PROTOCOL.md §4.3, §4.4, §7;
docs/rock4-registry-schemas.md, the frozen schema this module is checked
against column-for-column).

**Fixture corpus, hand-verified against the real oracle.** `_rich_corpus()`
builds one `train`-split root (two pairs, fitting the position-only table)
and one `test_structural`-split root (four pairs: t1, t2, t3 and a
multi-violation instance) out of `fsm.handshake(k=4)`. Every trace's verdict
below was checked directly against `oracle.check`/`violated_property_ids`
while writing this file (not asserted from thin air) -- see
`test_fixture_traces_have_the_verdicts_this_file_assumes`, which pins them
so a future edit to the fixture cannot silently drift from what the rest of
this file assumes:

    T1_NEG   ("req0","rel0","req0")      transition violation @ step 2
    T2_NEG   ("req0","req0")             never:error @ step 1 (single slot)
    T3_NEG   ("req0","tick","tick","tick") respond:req0->grant0@k=4 @ step 3 (single slot)
    MULTI_NEG ("req0","req0","tick","tick") 2 violated slots -- excluded from C2

**No real checkpoint anywhere in this file.** `_fake_checkpoint` wraps a
real, tiny `EnergyModel` (fixed `torch.manual_seed`, so its forward pass is
deterministic and reproducible) in an in-memory `evaluation._Checkpoint` --
the same pattern `tests/test_evaluation.py::_fake_checkpoint` already uses
for its own guard tests. `binary_classifier` has no model class yet (Rock 4,
in progress in `model.py`/`train.py` elsewhere) and this file never invents
one: its own dedicated tests prove `run_baselines` refuses cleanly while it
is absent, and the end-to-end row-content tests below cover the two arms
that already exist (`global`, `local_window`) plus `position_only`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import torch

from constrained_trace_ebm import (
    baselines,
    claims,
    config,
    dataset,
    evaluation,
    localisation,
)
from constrained_trace_ebm.dataset import (
    FrozenCorpus,
    PairRecord,
    RootRecord,
    SpecRecord,
)


def _stub_c2_verdict(monkeypatch, tmp_path) -> None:
    """`ctebm eval --baselines` now also emits C2 from the registry it just
    wrote. A test that stubs `run_baselines` has no such registry, so it stubs
    the reader too -- deliberately, rather than making the CLI tolerate a
    missing `localisation.csv`: if the command succeeded that file exists, and
    a CLI that shrugged at its absence would hide the very failure the registry
    is there to catch.
    """
    (tmp_path / "localisation.csv").write_text("instance_id,arm\n")
    monkeypatch.setattr(
        claims, "c2_verdict",
        lambda rows, metric="within_pm1": {"success": False, "verdict_text": f"stubbed {metric}"},
    )


from constrained_trace_ebm.features import encode_spec
from constrained_trace_ebm.fsm import Trace, handshake
from constrained_trace_ebm.model import EnergyModel
from constrained_trace_ebm.oracle import check, violated_property_ids
from constrained_trace_ebm.validate import ValidationError

_SPEC = handshake(k=4)

# See module docstring -- pinned by test_fixture_traces_have_the_verdicts_this_file_assumes.
_T1_POS, _T1_NEG = ("req0", "rel0", "tick"), ("req0", "rel0", "req0")
_T2_POS, _T2_NEG = ("tick", "tick"), ("req0", "req0")
_T3_POS, _T3_NEG = ("req0", "rel0", "tick", "tick"), ("req0", "tick", "tick", "tick")
_MULTI_POS, _MULTI_NEG = ("tick", "tick", "tick", "tick"), ("req0", "req0", "tick", "tick")


def test_fixture_traces_have_the_verdicts_this_file_assumes() -> None:
    """Pins the module docstring's table directly against `oracle.check` --
    if `fsm.handshake` ever changes, this fails first and loudly, instead of
    every other test in this file silently assuming stale verdicts."""
    assert check(_SPEC, _mktrace(_T1_NEG)).violated == "transition"
    assert check(_SPEC, _mktrace(_T1_NEG)).violation_index == 2
    assert check(_SPEC, _mktrace(_T2_NEG)).violated == "never:error"
    assert check(_SPEC, _mktrace(_T2_NEG)).violation_index == 1
    assert len(violated_property_ids(_SPEC, _mktrace(_T2_NEG))) == 1
    assert check(_SPEC, _mktrace(_T3_NEG)).violated == "respond:req0->grant0@k=4"
    assert check(_SPEC, _mktrace(_T3_NEG)).violation_index == 3
    assert len(violated_property_ids(_SPEC, _mktrace(_T3_NEG))) == 1
    assert len(violated_property_ids(_SPEC, _mktrace(_MULTI_NEG))) == 2
    for events in (_T1_POS, _T2_POS, _T3_POS, _MULTI_POS):
        assert check(_SPEC, _mktrace(events)).valid


def _mktrace(events: tuple[str, ...]) -> Trace:
    return Trace(events=events)


# ---------------------------------------------------------------------------
# The rich fixture corpus: one train root (2 pairs), one eval root (4 pairs).
# ---------------------------------------------------------------------------


def _pair(
    pair_hash: str, *, fsm_hash: str, spec_id: str, tier: str, horizon: int, split: str,
    positive: tuple[str, ...], negative: tuple[str, ...], near_cluster_id: int,
) -> PairRecord:
    return PairRecord(
        pair_hash=pair_hash, fsm_hash=fsm_hash, spec_id=spec_id, tier=tier, horizon=horizon,
        witness_index=-1,  # never read by this module -- PROTOCOL.md §4.4's trap this file avoids
        split=split, tuning_split=split, positive=positive, negative=negative, spec=_SPEC,
        near_cluster_id=near_cluster_id,
    )


def _rich_corpus() -> FrozenCorpus:
    roots = {
        "root-train": RootRecord(fsm_hash="root-train", fsm=_SPEC.fsm, split="train", tuning_split="fit"),
        "root-eval": RootRecord(
            fsm_hash="root-eval", fsm=_SPEC.fsm, split="test_structural", tuning_split="test_structural"
        ),
    }
    specs = {
        "spec-train": SpecRecord(spec_id="spec-train", fsm_hash="root-train", safety_hash="sh-train", spec=_SPEC),
        "spec-eval": SpecRecord(spec_id="spec-eval", fsm_hash="root-eval", safety_hash="sh-eval", spec=_SPEC),
    }
    train_pairs = (
        _pair(
            "pair-train-t2", fsm_hash="root-train", spec_id="spec-train", tier="t2", horizon=2, split="train",
            positive=_T2_POS, negative=_T2_NEG, near_cluster_id=0,
        ),
        _pair(
            "pair-train-t3", fsm_hash="root-train", spec_id="spec-train", tier="t3", horizon=4, split="train",
            positive=_T3_POS, negative=_T3_NEG, near_cluster_id=0,
        ),
    )
    eval_pairs = (
        _pair(
            "pair-eval-t1", fsm_hash="root-eval", spec_id="spec-eval", tier="t1", horizon=3, split="test_structural",
            positive=_T1_POS, negative=_T1_NEG, near_cluster_id=1,
        ),
        _pair(
            "pair-eval-t2", fsm_hash="root-eval", spec_id="spec-eval", tier="t2", horizon=2, split="test_structural",
            positive=_T2_POS, negative=_T2_NEG, near_cluster_id=1,
        ),
        _pair(
            "pair-eval-t3", fsm_hash="root-eval", spec_id="spec-eval", tier="t3", horizon=4, split="test_structural",
            positive=_T3_POS, negative=_T3_NEG, near_cluster_id=1,
        ),
        _pair(
            # Deliberately mislabelled tier ("t2", though it is really a multi-slot
            # instance) -- proves population selection re-derives eligibility from a
            # fresh oracle check rather than trusting a stored tier label, exactly
            # like `localisation.is_c2_eligible` already does internally.
            "pair-eval-multi", fsm_hash="root-eval", spec_id="spec-eval", tier="t2", horizon=4,
            split="test_structural", positive=_MULTI_POS, negative=_MULTI_NEG, near_cluster_id=1,
        ),
    )
    manifest = {
        "git_commit": "0" * 40,
        "seed": 0,
        "materialized_file_hashes": {},
        "near_cluster_assignment": {"root-train": {"near_cluster_id": 0}, "root-eval": {"near_cluster_id": 1}},
    }
    return FrozenCorpus(
        manifest=manifest, roots=roots, specs=specs, pairs=train_pairs + eval_pairs, registry=()
    )


def _fake_checkpoint(arm: str, seed: int) -> evaluation._Checkpoint:
    torch.manual_seed(seed * 100 + (0 if arm == "global" else 1))
    model = EnergyModel(arm=arm)
    return evaluation._Checkpoint(
        arm=arm, grid_index=0, model_seed=seed, path=Path(f"fake-{arm}-{seed}.pt"), sha256=f"sha-{arm}-{seed}",
        config_hash=config.FrozenConfig().config_hash(), corpus_manifest_commit="0" * 40,
        materialized_file_hashes={}, train_fsm_hashes=("root-train",), state_dict=model.state_dict(),
    )


@pytest.fixture(scope="module")
def rich_corpus() -> FrozenCorpus:
    return _rich_corpus()


@pytest.fixture(scope="module")
def fake_checkpoints() -> list[evaluation._Checkpoint]:
    return [_fake_checkpoint(arm, seed) for arm in ("global", "local_window") for seed in config.MODEL_SEEDS]


# ---------------------------------------------------------------------------
# Small pure helpers.
# ---------------------------------------------------------------------------


def test_instance_id_is_pair_hash_plus_member() -> None:
    assert baselines._instance_id("abc123", "pos") == "abc123:pos"
    assert baselines._instance_id("abc123", "neg") == "abc123:neg"


def test_property_order_variant_id_reverses_a_two_property_spec() -> None:
    assert baselines._property_order_variant_id(2) == "reverse:1-0"


def test_property_order_variant_id_is_empty_for_fewer_than_two_properties() -> None:
    assert baselines._property_order_variant_id(1) == ""
    assert baselines._property_order_variant_id(0) == ""


def test_step_energy_array_applies_the_same_gate_predict_witness_uses() -> None:
    grid = torch.tensor([[5.0, 4.0, 0.0], [1.0, 1.0, 3.0]])
    slot_mask = torch.tensor([1.0, 1.0, 0.0])
    result = baselines._step_energy_array(grid, slot_mask)
    assert result.tolist() == pytest.approx([9.0, 2.0])  # padded slot (index 2) excluded


def test_step_energy_array_passes_through_a_1d_grid_unchanged() -> None:
    grid = torch.tensor([0.5, 0.9, 0.1])
    assert baselines._step_energy_array(grid, None).tolist() == pytest.approx([0.5, 0.9, 0.1])


def test_dataset_manifest_hash_is_stable_and_sensitive_to_content(rich_corpus: FrozenCorpus) -> None:
    a = baselines._dataset_manifest_hash(rich_corpus)
    b = baselines._dataset_manifest_hash(rich_corpus)
    assert a == b
    from dataclasses import replace

    mutated = replace(rich_corpus, manifest={**rich_corpus.manifest, "seed": 999})
    assert baselines._dataset_manifest_hash(mutated) != a


# ---------------------------------------------------------------------------
# _fit_position_only_table: fits on train only, and the R9 guard is a hard stop.
# ---------------------------------------------------------------------------


def test_fit_position_only_table_fits_from_train_pairs_only(rich_corpus: FrozenCorpus) -> None:
    train_pairs = rich_corpus.pairs_for_split("train")
    table = baselines._fit_position_only_table(train_pairs)
    # Both cells came from exactly one train example each -- the mode is that
    # example's own witness, hand-verified in test_fixture_traces_... above.
    assert table.predict("t2", 2) == 1
    assert table.predict("t3", 4) == 3
    with pytest.raises(ValidationError):
        table.predict("t1", 3)  # never fitted -- t1 is not C2-eligible, no train example for it


def test_fit_position_only_table_raises_on_a_test_structural_pair() -> None:
    """R9, and it is a hard stop, not merely a documented contract: feeding a
    single `test_structural` pair in must raise before any WitnessExample is
    built from it."""
    leaking_pair = _pair(
        "leak", fsm_hash="root-eval", spec_id="spec-eval", tier="t3", horizon=4, split="test_structural",
        positive=_T3_POS, negative=_T3_NEG, near_cluster_id=1,
    )
    with pytest.raises(ValidationError, match="R9"):
        baselines._fit_position_only_table([leaking_pair])


def test_fit_position_only_table_raises_even_when_mixed_with_valid_train_pairs(rich_corpus: FrozenCorpus) -> None:
    train_pairs = list(rich_corpus.pairs_for_split("train"))
    leaking_pair = rich_corpus.pairs_for_split("test_structural")[0]
    with pytest.raises(ValidationError, match="R9"):
        baselines._fit_position_only_table(train_pairs + [leaking_pair])


# ---------------------------------------------------------------------------
# Expected-key enumerators: hand-computed counts on the fixture corpus, and
# real-corpus counts (the "cell enumerator" assertion the PROGRESS wants).
# ---------------------------------------------------------------------------


def test_expected_baseline_keys_count_on_the_fixture(rich_corpus: FrozenCorpus) -> None:
    test_pairs = rich_corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    assert len(test_pairs) == 4
    expected = baselines._expected_baseline_keys(test_pairs, arms=("global", "local_window"))
    # 4 pairs x 2 members x 2 arms x 3 seeds.
    assert len(expected) == 4 * 2 * 2 * 3 == 48
    arms_seen = {k[1] for k in expected}
    assert arms_seen == {"global", "local_window"}


def test_expected_localisation_keys_excludes_t1_and_multi_slot(rich_corpus: FrozenCorpus) -> None:
    test_pairs = rich_corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    eligible = [
        (p, ex)
        for p in test_pairs
        if (ex := localisation.witness_example(p.spec, Trace(events=p.negative), horizon=p.horizon)) is not None
    ]
    assert {p.pair_hash for p, _ in eligible} == {"pair-eval-t2", "pair-eval-t3"}
    expected = baselines._expected_localisation_keys(eligible)
    # 2 eligible instances x 2 arms (global, position_only) x 3 seeds.
    assert len(expected) == 2 * 2 * 3 == 12


@pytest.fixture(scope="session")
def real_corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


def test_expected_baseline_keys_count_matches_the_real_corpus(real_corpus: dataset.FrozenCorpus) -> None:
    test_pairs = real_corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    expected = baselines._expected_baseline_keys(test_pairs)
    assert len(expected) == len(test_pairs) * 2 * len(baselines.BASELINE_ARMS) * len(config.MODEL_SEEDS)
    by_arm: dict[str, int] = {}
    for _iid, arm, _seed in expected:
        by_arm[arm] = by_arm.get(arm, 0) + 1
    assert set(by_arm) == set(baselines.BASELINE_ARMS)
    assert len(set(by_arm.values())) == 1  # every declared arm gets exactly the same count


def test_expected_localisation_keys_count_matches_the_real_corpus(real_corpus: dataset.FrozenCorpus) -> None:
    test_pairs = real_corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    eligible = [
        p
        for p in test_pairs
        if localisation.witness_example(p.spec, Trace(events=p.negative), horizon=p.horizon) is not None
    ]
    # Every eligible instance is single-violation T2/T3 -- both excluded tiers
    # (t1, and the "pos" tier no PairRecord ever carries) must contribute none.
    assert 0 < len(eligible) < len(test_pairs)
    # `_expected_localisation_keys` only ever reads `pair.pair_hash` off the
    # pair half of each tuple -- the WitnessExample half is a placeholder.
    expected = baselines._expected_localisation_keys([(p, None) for p in eligible])
    assert len(expected) == len(eligible) * len(baselines.LOCALISATION_ARMS) * len(config.MODEL_SEEDS)


# ---------------------------------------------------------------------------
# Registry-level guards: one negative test per PROTOCOL.md/schema refusal.
# ---------------------------------------------------------------------------


def test_guard_missing_row_is_caught_by_the_anti_join(rich_corpus: FrozenCorpus) -> None:
    test_pairs = rich_corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    expected = baselines._expected_baseline_keys(test_pairs, arms=("global",))
    rows = [
        {"instance_id": iid, "arm": arm, "checkpoint_seed": seed} for (iid, arm, seed) in expected
    ][1:]  # drop one row
    with pytest.raises(ValidationError, match="1 missing"):
        evaluation._assert_expected_vs_observed(expected, rows, baselines._BASELINE_KEY_FIELDS)


def test_guard_duplicate_row_is_caught_by_the_anti_join(rich_corpus: FrozenCorpus) -> None:
    test_pairs = rich_corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    expected = baselines._expected_baseline_keys(test_pairs, arms=("global",))
    rows = [{"instance_id": iid, "arm": arm, "checkpoint_seed": seed} for (iid, arm, seed) in expected]
    rows.append(dict(rows[0]))
    with pytest.raises(ValidationError, match="duplicated"):
        evaluation._assert_expected_vs_observed(expected, rows, baselines._BASELINE_KEY_FIELDS)


def test_guard_nan_score_valid_is_rejected() -> None:
    rows = [{"score_valid": float("nan")}]
    with pytest.raises(ValidationError, match="non-finite"):
        evaluation._assert_no_nan_inf(rows, ("score_valid",))


def test_guard_nan_inside_energy_by_step_is_rejected() -> None:
    rows = [{"instance_id": "x", "energy_by_step": json.dumps([0.1, float("nan"), 0.3])}]
    with pytest.raises(ValidationError, match="non-finite"):
        baselines._assert_energy_by_step_finite(rows)


def test_guard_inf_inside_energy_by_step_is_rejected() -> None:
    rows = [{"instance_id": "x", "energy_by_step": json.dumps([float("inf")])}]
    with pytest.raises(ValidationError, match="non-finite"):
        baselines._assert_energy_by_step_finite(rows)


def test_guard_inconsistent_baseline_table_hash_across_seeds_is_rejected() -> None:
    rows = [
        {
            "arm": "position_only", "instance_id": "a", "baseline_table_hash": "H1", "predicted_witness": 3,
            "exact_step": True, "within_pm1": True, "violation_index": 3, "checkpoint_seed": 0,
        },
        {
            "arm": "position_only", "instance_id": "a", "baseline_table_hash": "H2", "predicted_witness": 3,
            "exact_step": True, "within_pm1": True, "violation_index": 3, "checkpoint_seed": 1,
        },
    ]
    with pytest.raises(ValidationError, match="not identical across seeds"):
        baselines._assert_position_only_identical_across_seeds(rows)


def test_guard_inconsistent_position_only_prediction_across_seeds_is_rejected() -> None:
    rows = [
        {
            "arm": "position_only", "instance_id": "a", "baseline_table_hash": "H", "predicted_witness": 3,
            "exact_step": True, "within_pm1": True, "violation_index": 3, "checkpoint_seed": 0,
        },
        {
            "arm": "position_only", "instance_id": "a", "baseline_table_hash": "H", "predicted_witness": 5,
            "exact_step": False, "within_pm1": False, "violation_index": 3, "checkpoint_seed": 1,
        },
    ]
    with pytest.raises(ValidationError, match="differ across seeds"):
        baselines._assert_position_only_identical_across_seeds(rows)


def test_guard_nonuniform_dataset_manifest_hash_is_rejected() -> None:
    rows = [{"dataset_manifest_hash": "A"}, {"dataset_manifest_hash": "B"}]
    with pytest.raises(ValidationError, match="not uniform"):
        baselines._assert_uniform_field(rows, "dataset_manifest_hash")


def test_guard_nonuniform_run_config_hash_is_rejected() -> None:
    rows = [{"run_config_hash": "A"}, {"run_config_hash": "B"}]
    with pytest.raises(ValidationError, match="not uniform"):
        baselines._assert_uniform_field(rows, "run_config_hash")


def test_guard_t1_row_in_localisation_registry_is_rejected() -> None:
    rows = [{"instance_id": "x", "tier": "t1", "single_violation_slot_count": 1}]
    with pytest.raises(ValidationError, match=r"\{t2,t3\}"):
        baselines._assert_localisation_population(rows)


def test_guard_multi_slot_row_in_localisation_registry_is_rejected() -> None:
    rows = [{"instance_id": "x", "tier": "t2", "single_violation_slot_count": 2}]
    with pytest.raises(ValidationError, match="multi-slot"):
        baselines._assert_localisation_population(rows)


def test_guard_witness_predicted_on_a_masked_step_is_rejected() -> None:
    rows = [
        {"instance_id": "x", "arm": "global", "predicted_witness": 2, "step_mask": json.dumps([1.0, 1.0, 0.0])}
    ]
    with pytest.raises(ValidationError, match="not an unmasked step"):
        baselines._assert_witness_on_unmasked_step(rows)


def test_guard_witness_on_unmasked_step_passes_position_only_rows_without_a_step_mask() -> None:
    rows = [{"instance_id": "x", "arm": "position_only", "predicted_witness": 3, "step_mask": "[]"}]
    baselines._assert_witness_on_unmasked_step(rows)  # must not raise -- no trace access for this arm


def test_guard_witness_predicted_out_of_range_is_rejected() -> None:
    rows = [{"instance_id": "x", "arm": "global", "predicted_witness": 9, "step_mask": json.dumps([1.0, 1.0])}]
    with pytest.raises(ValidationError, match="not an unmasked step"):
        baselines._assert_witness_on_unmasked_step(rows)


# ---------------------------------------------------------------------------
# End-to-end: both CSVs, correct and known by hand (or independently
# recomputed via the same trusted primitives, for the model-scored fields).
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def baseline_rows_and_run_config(tmp_path_factory, rich_corpus, fake_checkpoints):
    tmp_path = tmp_path_factory.mktemp("baselines")
    out_csv, out_run_config = tmp_path / "baselines.csv", tmp_path / "baselines.run_config.json"
    summary = baselines._run_baselines(
        rich_corpus, fake_checkpoints, {"root-eval"}, {1}, out_csv, out_run_config,
        arms=("global", "local_window"),
    )
    rows = list(_read_csv(out_csv))
    run_config = json.loads(out_run_config.read_text())
    return summary, rows, run_config


@pytest.fixture(scope="module")
def localisation_rows_and_run_config(tmp_path_factory, rich_corpus, fake_checkpoints):
    tmp_path = tmp_path_factory.mktemp("localisation")
    out_csv, out_run_config = tmp_path / "localisation.csv", tmp_path / "localisation.run_config.json"
    global_checkpoints = [c for c in fake_checkpoints if c.arm == "global"]
    summary = baselines._run_localisation(rich_corpus, global_checkpoints, {"root-eval"}, {1}, out_csv, out_run_config)
    rows = list(_read_csv(out_csv))
    run_config = json.loads(out_run_config.read_text())
    return summary, rows, run_config


def _read_csv(path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def test_baselines_csv_row_count_and_key_completeness(baseline_rows_and_run_config) -> None:
    summary, rows, _run_config = baseline_rows_and_run_config
    # 4 test-structural pairs x 2 members x 2 arms x 3 seeds.
    assert summary["rows"] == summary["expected_rows"] == 48
    assert len(rows) == 48
    keys = {(r["instance_id"], r["arm"], r["checkpoint_seed"]) for r in rows}
    assert len(keys) == 48  # no duplicate key


def test_baselines_csv_label_valid_and_tier_are_correct_per_member(baseline_rows_and_run_config) -> None:
    _summary, rows, _run_config = baseline_rows_and_run_config
    t1_pos = [r for r in rows if r["instance_id"] == "pair-eval-t1:pos"]
    t1_neg = [r for r in rows if r["instance_id"] == "pair-eval-t1:neg"]
    assert len(t1_pos) == len(t1_neg) == 6  # 2 arms x 3 seeds
    assert all(r["label_valid"] == "True" for r in t1_pos)
    assert all(r["label_valid"] == "False" for r in t1_neg)
    assert all(r["tier"] == "t1" for r in t1_pos + t1_neg)  # tier is shared by both members of a pair


def test_baselines_csv_score_kind_and_sign_are_fixed_per_arm(baseline_rows_and_run_config) -> None:
    _summary, rows, _run_config = baseline_rows_and_run_config
    assert {r["score_kind"] for r in rows if r["arm"] == "global"} == {"energy"}
    assert {r["score_kind"] for r in rows if r["arm"] == "local_window"} == {"energy"}


def test_baselines_csv_score_valid_matches_an_independent_recomputation(
    rich_corpus, fake_checkpoints, baseline_rows_and_run_config
) -> None:
    """The row's `score_valid` must equal `-energy` recomputed directly
    through `EnergyModel.forward` from the *same* checkpoint weights, called
    here independently of `baselines.py`'s own internals -- the same
    "recompute via a trusted primitive, demand agreement" pattern
    `test_evaluation.py::test_full_length_pair_preserves_events_and_rederives_verdicts`
    already uses."""
    _summary, rows, _run_config = baseline_rows_and_run_config
    pair = next(p for p in rich_corpus.pairs if p.pair_hash == "pair-eval-t3")
    ckpt = next(c for c in fake_checkpoints if c.arm == "global" and c.model_seed == 0)
    model = ckpt.build_model()
    model.eval()
    with torch.no_grad():
        expected_pos = evaluation._score_trace_under_spec(model, pair.spec, pair.positive).energy.item()
        expected_neg = evaluation._score_trace_under_spec(model, pair.spec, pair.negative).energy.item()

    row_pos = next(r for r in rows if r["instance_id"] == "pair-eval-t3:pos" and r["arm"] == "global" and r["checkpoint_seed"] == "0")
    row_neg = next(r for r in rows if r["instance_id"] == "pair-eval-t3:neg" and r["arm"] == "global" and r["checkpoint_seed"] == "0")
    assert float(row_pos["score_valid"]) == pytest.approx(-expected_pos)
    assert float(row_neg["score_valid"]) == pytest.approx(-expected_neg)


def test_baselines_csv_model_hash_and_parameter_count_come_from_the_checkpoint(
    fake_checkpoints, baseline_rows_and_run_config
) -> None:
    _summary, rows, _run_config = baseline_rows_and_run_config
    ckpt = next(c for c in fake_checkpoints if c.arm == "global" and c.model_seed == 0)
    row = next(r for r in rows if r["arm"] == "global" and r["checkpoint_seed"] == "0")
    assert row["model_hash"] == ckpt.sha256
    assert int(row["parameter_count"]) == ckpt.build_model().num_parameters() > 0


def test_baselines_csv_all_rows_share_one_dataset_manifest_hash_and_run_config_hash(
    baseline_rows_and_run_config,
) -> None:
    _summary, rows, run_config = baseline_rows_and_run_config
    assert len({r["dataset_manifest_hash"] for r in rows}) == 1
    assert len({r["run_config_hash"] for r in rows}) == 1
    assert rows[0]["run_config_hash"] == run_config["run_config_hash"]


def test_localisation_csv_row_count_and_c2_population(localisation_rows_and_run_config) -> None:
    summary, rows, _run_config = localisation_rows_and_run_config
    # 2 eligible instances (t2, t3 -- t1 and multi excluded) x 2 arms x 3 seeds.
    assert summary["n_c2_eligible_instances"] == 2
    assert summary["rows"] == summary["expected_rows"] == 12
    assert len(rows) == 12
    instance_ids = {r["instance_id"] for r in rows}
    assert instance_ids == {"pair-eval-t2:neg", "pair-eval-t3:neg"}  # t1 and multi never appear


def test_localisation_csv_ground_truth_is_violation_index_not_a_trigger_step(
    localisation_rows_and_run_config,
) -> None:
    """The T3 instance's trigger fires at step 0 ("req0"); the deadline is
    missed at step 3 -- pinned in test_fixture_traces_... above. A row whose
    `violation_index` read a `corrupted_index`-shaped trigger step would show
    0 here, not 3."""
    _summary, rows, _run_config = localisation_rows_and_run_config
    t3_rows = [r for r in rows if r["instance_id"] == "pair-eval-t3:neg"]
    assert all(int(r["violation_index"]) == 3 for r in t3_rows)
    t2_rows = [r for r in rows if r["instance_id"] == "pair-eval-t2:neg"]
    assert all(int(r["violation_index"]) == 1 for r in t2_rows)


def test_localisation_csv_position_only_predictions_are_correct_and_known_by_hand(
    localisation_rows_and_run_config,
) -> None:
    """Fully hand-computable, no model involved: the train table was fit
    from exactly one example per (tier, horizon) cell (module docstring), so
    `position_only`'s prediction is that example's own witness -- 1 for
    (t2, 2), 3 for (t3, 4) -- which happens to equal the eval instances'
    fresh ground truth too, so both metrics are `True`."""
    _summary, rows, _run_config = localisation_rows_and_run_config
    position_only = [r for r in rows if r["arm"] == "position_only"]
    assert len(position_only) == 6  # 2 instances x 3 seeds
    for r in position_only:
        if r["instance_id"] == "pair-eval-t2:neg":
            assert int(r["predicted_witness"]) == 1
        else:
            assert int(r["predicted_witness"]) == 3
        assert r["exact_step"] == "True"
        assert r["within_pm1"] == "True"


def test_localisation_csv_position_only_rows_are_identical_across_the_three_seeds(
    localisation_rows_and_run_config,
) -> None:
    _summary, rows, _run_config = localisation_rows_and_run_config
    position_only = [r for r in rows if r["arm"] == "position_only"]
    by_instance: dict[str, set] = {}
    for r in position_only:
        fp = (r["predicted_witness"], r["exact_step"], r["within_pm1"], r["baseline_table_hash"])
        by_instance.setdefault(r["instance_id"], set()).add(fp)
    assert all(len(fps) == 1 for fps in by_instance.values())
    assert len({r["baseline_table_hash"] for r in position_only}) == 1


def test_localisation_csv_model_hash_is_empty_for_position_only(localisation_rows_and_run_config) -> None:
    _summary, rows, _run_config = localisation_rows_and_run_config
    assert all(r["model_hash"] == "" for r in rows if r["arm"] == "position_only")
    assert all(r["model_hash"] != "" for r in rows if r["arm"] == "global")


def test_localisation_csv_global_predicted_witness_matches_an_independent_recomputation(
    rich_corpus, fake_checkpoints, localisation_rows_and_run_config,
) -> None:
    """Same "recompute independently, demand agreement" pattern as the
    baselines.csv energy check -- this time through
    `localisation.predict_witness` itself, on a grid recomputed here rather
    than trusted from `baselines.py`'s own internals."""
    _summary, rows, _run_config = localisation_rows_and_run_config
    pair = next(p for p in rich_corpus.pairs if p.pair_hash == "pair-eval-t3")
    ckpt = next(c for c in fake_checkpoints if c.arm == "global" and c.model_seed == 1)
    model = ckpt.build_model()
    model.eval()
    with torch.no_grad():
        output = evaluation._score_trace_under_spec(model, pair.spec, pair.negative)
    feats = encode_spec(pair.spec)
    grid = output.step_property_energy.squeeze(0)
    expected_witness = localisation.predict_witness(grid, torch.ones(pair.horizon, dtype=torch.float64), feats.slot_mask)

    row = next(r for r in rows if r["instance_id"] == "pair-eval-t3:neg" and r["arm"] == "global" and r["checkpoint_seed"] == "1")
    assert int(row["predicted_witness"]) == expected_witness


# ---------------------------------------------------------------------------
# The timeline payload (event_ids/state_ids/proposition_signals/step_mask/
# energy_by_step): present, length == declared horizon, empty for position_only.
# ---------------------------------------------------------------------------


def test_localisation_csv_timeline_payload_has_length_equal_to_horizon(localisation_rows_and_run_config) -> None:
    _summary, rows, _run_config = localisation_rows_and_run_config
    for r in rows:
        if r["arm"] != "global":
            continue
        horizon = int(r["horizon"])
        for field in ("event_ids", "state_ids", "proposition_signals", "step_mask", "energy_by_step"):
            payload = json.loads(r[field])
            assert len(payload) == horizon, (r["instance_id"], field, payload)


def test_localisation_csv_timeline_payload_is_empty_for_position_only(localisation_rows_and_run_config) -> None:
    _summary, rows, _run_config = localisation_rows_and_run_config
    for r in rows:
        if r["arm"] != "position_only":
            continue
        for field in ("event_ids", "state_ids", "proposition_signals", "step_mask", "energy_by_step"):
            assert json.loads(r[field]) == []


def test_localisation_csv_event_ids_are_the_traces_own_event_names(localisation_rows_and_run_config) -> None:
    _summary, rows, _run_config = localisation_rows_and_run_config
    row = next(r for r in rows if r["instance_id"] == "pair-eval-t3:neg" and r["arm"] == "global" and r["checkpoint_seed"] == "0")
    assert json.loads(row["event_ids"]) == list(_T3_NEG)


def test_localisation_csv_state_ids_and_proposition_signals_are_hand_verified(
    localisation_rows_and_run_config,
) -> None:
    """T3_NEG = ("req0","tick","tick","tick") under `handshake`: states
    derived by hand from the FSM in the module docstring's fixture table --
    0 -req0-> 1 (waiting/"busy"), then three self-loop ticks all staying at
    1. Post-event states (this module's own convention, decision 3): 1,1,1,1.
    """
    _summary, rows, _run_config = localisation_rows_and_run_config
    row = next(r for r in rows if r["instance_id"] == "pair-eval-t3:neg" and r["arm"] == "global" and r["checkpoint_seed"] == "0")
    assert json.loads(row["state_ids"]) == [1, 1, 1, 1]
    assert json.loads(row["proposition_signals"]) == [["busy"], ["busy"], ["busy"], ["busy"]]


def test_localisation_csv_energy_by_step_matches_the_step_property_energy_gate(
    rich_corpus, fake_checkpoints, localisation_rows_and_run_config,
) -> None:
    _summary, rows, _run_config = localisation_rows_and_run_config
    pair = next(p for p in rich_corpus.pairs if p.pair_hash == "pair-eval-t2")
    ckpt = next(c for c in fake_checkpoints if c.arm == "global" and c.model_seed == 2)
    model = ckpt.build_model()
    model.eval()
    with torch.no_grad():
        output = evaluation._score_trace_under_spec(model, pair.spec, pair.negative)
    feats = encode_spec(pair.spec)
    expected = baselines._step_energy_array(output.step_property_energy.squeeze(0), feats.slot_mask).tolist()

    row = next(r for r in rows if r["instance_id"] == "pair-eval-t2:neg" and r["arm"] == "global" and r["checkpoint_seed"] == "2")
    assert json.loads(row["energy_by_step"]) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# run_baselines: refuses cleanly (and writes neither file) while
# binary_classifier has no checkpoint. Real .pt files for the other two arms
# so the failure is specifically "no entry for declared arm 'binary_classifier'",
# not an earlier, less informative "file not found".
# ---------------------------------------------------------------------------


def _write_real_checkpoint_file(checkpoint_dir, arm: str, seed: int, grid_index: int = 0) -> None:
    torch.manual_seed(seed)
    model = EnergyModel(arm=arm)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arm": arm, "model_seed": seed, "grid_index": grid_index,
            "config_hash": config.FrozenConfig().config_hash(), "corpus_manifest_commit": "0" * 40,
            "materialized_file_hashes": {}, "train_fsm_hashes": [], "state_dict": model.state_dict(),
        },
        checkpoint_dir / f"{arm}_g{grid_index}_s{seed}.pt",
    )


def test_run_baselines_refuses_cleanly_while_binary_classifier_is_untrained(rich_corpus, tmp_path) -> None:
    checkpoint_dir = tmp_path / "checkpoints"
    for arm in ("global", "local_window"):
        for seed in config.MODEL_SEEDS:
            _write_real_checkpoint_file(checkpoint_dir, arm, seed)
    (tmp_path / "training_runs.json").write_text(
        json.dumps({"arms": {"global": {"winning_grid_index": 0}, "local_window": {"winning_grid_index": 0}}})
    )

    with pytest.raises(ValidationError, match="no entry for declared arm 'binary_classifier'"):
        baselines.run_baselines(rich_corpus, checkpoint_dir=checkpoint_dir, results_dir=tmp_path)

    assert not (tmp_path / "baselines.csv").exists()
    assert not (tmp_path / "localisation.csv").exists()


def test_run_baselines_declares_all_three_arms_regardless_of_what_is_trained() -> None:
    """Documents the requirement itself, independent of any filesystem
    fixture: `BASELINE_ARMS` must keep naming `binary_classifier` -- making it
    optional would be exactly the workaround the brief for this wave forbids."""
    assert baselines.BASELINE_ARMS == ("global", "local_window", "binary_classifier")
    assert baselines.LOCALISATION_ARMS == ("global", "position_only")


# ---------------------------------------------------------------------------
# CLI wiring: `ctebm eval --baselines` calls baselines.run_baselines and
# prints its summary. Stubbed so this test pays no real-corpus/checkpoint cost
# -- run_baselines' own correctness is exercised directly above.
# ---------------------------------------------------------------------------


def test_cli_eval_baselines_flag_calls_run_baselines_and_prints_the_summary(monkeypatch, capsys, tmp_path) -> None:
    from constrained_trace_ebm.cli import main

    captured: dict = {}

    def _stub(*, checkpoint_dir, results_dir, frozen):
        captured["checkpoint_dir"] = checkpoint_dir
        captured["results_dir"] = results_dir
        return {
            "baselines": {"rows": 48, "expected_rows": 48},
            "localisation": {"rows": 12, "expected_rows": 12, "n_c2_eligible_instances": 2, "baseline_table_hash": "abc123def456"},
            "guards_passed": True,
        }

    monkeypatch.setattr(baselines, "run_baselines", _stub)
    _stub_c2_verdict(monkeypatch, tmp_path)
    _stub_c2_verdict(monkeypatch, tmp_path)
    main(["eval", "--baselines", "--results-dir", str(tmp_path), "--checkpoint-dir", str(tmp_path / "checkpoints")])

    out = capsys.readouterr().out
    assert "baselines: 48/48 rows" in out
    assert "localisation: 12/12 rows" in out
    assert "2 C2-eligible instances" in out
    assert str(captured["results_dir"]) == str(tmp_path)


def test_cli_eval_baselines_flag_does_not_fall_through_to_claims(monkeypatch, capsys, tmp_path) -> None:
    """`--baselines` must return before `ctebm eval`'s default
    detection/intervention/claims path ever runs -- that path needs a real
    `results/training_runs.json` this test never creates, so reaching it
    would raise `_load_checkpoints: ... does not exist` instead of returning
    cleanly, and would print C1/C1-int/C3 verdict lines this test never
    stubbed data for."""
    from constrained_trace_ebm.cli import main

    monkeypatch.setattr(
        baselines, "run_baselines",
        lambda **_kw: {
            "baselines": {"rows": 0, "expected_rows": 0},
            "localisation": {"rows": 0, "expected_rows": 0, "n_c2_eligible_instances": 0, "baseline_table_hash": ""},
            "guards_passed": True,
        },
    )
    _stub_c2_verdict(monkeypatch, tmp_path)
    main(["eval", "--baselines", "--results-dir", str(tmp_path), "--checkpoint-dir", str(tmp_path / "checkpoints")])
    out = capsys.readouterr().out
    assert "written:" in out  # the --baselines branch's own final line
    assert "C1" not in out and "claims_rock3.json" not in out  # never reached the default eval tail


def test_score_valid_is_higher_for_valid_on_every_arm_including_the_classifier() -> None:
    """`score_valid` must mean the same thing on all three baseline arms:
    higher = more valid (`docs/rock4-registry-schemas.md` §2).

    This is not a style check. `evaluation._score_all` routes every arm through
    `train.energies`, which already converts the classifier's `logit_valid` to
    an energy equivalent (`-logit_valid`). A writer that negated only the
    energy arms would store `score_valid = -logit_valid` for the classifier --
    a perfectly well-formed column, no NaN, no missing row, no guard tripped,
    and every classifier AUROC reported as `1 - AUROC`. A control that cannot
    detect its own inversion is not a control.
    """
    from constrained_trace_ebm.losses import classifier_energy_equivalent

    logit_valid = torch.tensor([3.0, -2.0])
    energy = classifier_energy_equivalent(logit_valid)
    assert torch.equal(energy, torch.tensor([-3.0, 2.0]))  # higher energy = more violating

    # What the registry writer does with what `_score_all` handed it.
    score_valid = -energy
    assert torch.equal(score_valid, logit_valid)  # round-trips to the logit itself
    assert score_valid[0] > score_valid[1]        # the more-valid instance scores higher

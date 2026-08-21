"""Tests for `constrained_trace_ebm.evaluation` -- the Rock 3 scoring module.

Fast and targeted: no retraining, and the real corpus (`~3s` to load and
hash-verify) is loaded once for the whole session. Guard tests construct
`evaluation._Checkpoint` in-memory rather than writing real `.pt` files --
the guard functions only ever read plain fields off it, never `torch.load`
it again, so a real checkpoint file buys the tests nothing but wall time.
"""

from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from constrained_trace_ebm import config, dataset, evaluation
from constrained_trace_ebm.fsm import Trace
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.validate import ValidationError


@pytest.fixture(scope="session")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


@pytest.fixture(scope="session")
def real_checkpoints() -> list[evaluation._Checkpoint]:
    return evaluation._load_checkpoints(Path("results/checkpoints"), Path("results/training_runs.json"))


def _fake_checkpoint(**overrides) -> evaluation._Checkpoint:
    defaults = {
        "arm": "global",
        "grid_index": 7,
        "model_seed": 0,
        "path": Path("fake.pt"),
        "sha256": "0" * 64,
        "config_hash": config.FrozenConfig().config_hash(),
        "corpus_manifest_commit": "deadbeefdeadbeef",
        "materialized_file_hashes": {"roots.json": "x", "specs.json": "x", "pairs.json": "x", "registry.json": "x"},
        "train_fsm_hashes": (),
        "state_dict": {},
    }
    defaults.update(overrides)
    return evaluation._Checkpoint(**defaults)


# ---------------------------------------------------------------------------
# _auroc / _paired_ranking_accuracy: hand-computed values only, never a
# second implementation of the same formula.
# ---------------------------------------------------------------------------


def test_auroc_perfect_separation() -> None:
    # Every positive scores strictly below every negative -> every one of the
    # 2x2=4 cross pairs is a win for the negative (E_neg > E_pos).
    assert evaluation._auroc([0.0, 1.0], [5.0, 6.0]) == 1.0


def test_auroc_reversed_separation() -> None:
    # Every positive scores strictly above every negative -> 0 of 4 wins.
    assert evaluation._auroc([5.0, 6.0], [0.0, 1.0]) == 0.0


def test_auroc_all_ties() -> None:
    # Every one of the 3x3=9 cross pairs ties -> 0.5 credit each -> 0.5 overall.
    assert evaluation._auroc([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 0.5


def test_auroc_hand_computed_asymmetric_case() -> None:
    """pos = [0, 2], neg = [1, 1, 3]: 2x3 = 6 cross pairs, by hand:
      (neg=1, pos=0) -> win  (1 > 0)
      (neg=1, pos=2) -> loss (1 < 2)
      (neg=1, pos=0) -> win
      (neg=1, pos=2) -> loss
      (neg=3, pos=0) -> win
      (neg=3, pos=2) -> win
    4 wins, 0 ties, 2 losses -> 4/6.
    """
    assert evaluation._auroc([0.0, 2.0], [1.0, 1.0, 3.0]) == pytest.approx(4 / 6)


def test_auroc_empty_lists_raise() -> None:
    with pytest.raises(ValidationError, match="empty"):
        evaluation._auroc([], [1.0])
    with pytest.raises(ValidationError, match="empty"):
        evaluation._auroc([1.0], [])


def test_paired_ranking_accuracy_hand_computed_with_a_tie() -> None:
    # Aligned pairs: (pos=0,neg=1)->win, (pos=1,neg=1)->tie(0.5), (pos=2,neg=0)->loss.
    result = evaluation._paired_ranking_accuracy([0.0, 1.0, 2.0], [1.0, 1.0, 0.0])
    assert result == pytest.approx((1.0 + 0.5 + 0.0) / 3)


def test_paired_ranking_accuracy_length_mismatch_raises() -> None:
    with pytest.raises(ValidationError, match="aligned"):
        evaluation._paired_ranking_accuracy([1.0], [1.0, 2.0])


# ---------------------------------------------------------------------------
# Full-length PrefixPair construction: preserves events exactly, re-derives
# (never inherits) the L1 verdicts, and rejects a corrupted pair.
# ---------------------------------------------------------------------------


def test_full_length_pair_preserves_events_and_rederives_verdicts(corpus: dataset.FrozenCorpus) -> None:
    pair = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)[0]
    example = evaluation._full_length_pair(pair)

    assert example.positive == pair.positive
    assert example.negative == pair.negative
    assert example.length == len(pair.positive) == len(pair.negative)

    fresh_pos = check(pair.spec, Trace(events=pair.positive))
    fresh_neg = check(pair.spec, Trace(events=pair.negative))
    assert fresh_pos.valid and not fresh_neg.valid
    assert example.positive_violation_index == fresh_pos.violation_index
    assert example.negative_violation_index == fresh_neg.violation_index


def test_full_length_pair_raises_if_positive_member_is_invalid(corpus: dataset.FrozenCorpus) -> None:
    pair = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)[0]
    doctored = replace(pair, positive=pair.negative)  # both members now the invalid trace
    with pytest.raises(ValidationError, match="not oracle-valid"):
        evaluation._full_length_pair(doctored)


def test_full_length_pair_raises_if_negative_member_is_valid(corpus: dataset.FrozenCorpus) -> None:
    pair = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)[0]
    doctored = replace(pair, negative=pair.positive)  # both members now the valid trace
    with pytest.raises(ValidationError, match="oracle-valid at full length"):
        evaluation._full_length_pair(doctored)


# ---------------------------------------------------------------------------
# Expected-table generator and the anti-join (guard 6).
# ---------------------------------------------------------------------------


def test_expected_detection_keys_count_matches_the_real_corpus(corpus: dataset.FrozenCorpus) -> None:
    # 455 (spec_id, tier) cells x 3 declared arms x 3 seeds. Was 2730 while
    # `DECLARED_ARMS` held two arms; Rock 4 added `local_window`, which
    # PROTOCOL.md §4.6 names alongside global and event-only as the three arms
    # sharing the grid, and §7 requires every declared arm in every cell.
    assert len(evaluation.DECLARED_ARMS) == 3
    expected = evaluation._expected_detection_keys(corpus)
    assert len(expected) == 4095


def _rows_from_keys(keys) -> list[dict]:
    return [
        {"spec_id": k[0], "tier": k[1], "split": k[2], "regime": k[3], "arm": k[4], "checkpoint_seed": k[5]}
        for k in keys
    ]


def test_anti_join_detects_an_injected_missing_row(corpus: dataset.FrozenCorpus) -> None:
    expected = evaluation._expected_detection_keys(corpus)
    rows = _rows_from_keys(expected)[1:]  # drop one row
    result = evaluation._anti_join(expected, rows, evaluation._DETECTION_KEY_FIELDS)
    assert len(result["missing"]) == 1
    assert not result["duplicates"]
    assert not result["extra"]

    with pytest.raises(ValidationError, match="1 missing"):
        evaluation._assert_expected_vs_observed(expected, rows, evaluation._DETECTION_KEY_FIELDS)


def test_anti_join_detects_an_injected_duplicate_row(corpus: dataset.FrozenCorpus) -> None:
    expected = evaluation._expected_detection_keys(corpus)
    rows = _rows_from_keys(expected)
    rows.append(dict(rows[0]))  # duplicate one row
    result = evaluation._anti_join(expected, rows, evaluation._DETECTION_KEY_FIELDS)
    assert not result["missing"]
    assert len(result["duplicates"]) == 1

    with pytest.raises(ValidationError, match="duplicated"):
        evaluation._assert_expected_vs_observed(expected, rows, evaluation._DETECTION_KEY_FIELDS)


# ---------------------------------------------------------------------------
# Guards 1-5, each fired directly against an in-memory doctored checkpoint.
# ---------------------------------------------------------------------------


def test_guard_stale_checkpoint_fires_on_wrong_config_hash() -> None:
    fake = _fake_checkpoint(config_hash="wrong" * 12 + "wrongwr")
    with pytest.raises(ValidationError, match="stale checkpoint"):
        evaluation._guard_stale_checkpoints([fake])


def test_guard_artifact_hash_divergence_fires(corpus: dataset.FrozenCorpus) -> None:
    fake = _fake_checkpoint()  # default materialized_file_hashes never matches a real corpus
    with pytest.raises(ValidationError, match="artifact hash divergence"):
        evaluation._guard_artifact_hashes([fake], corpus)


def test_guard_commit_consistency_fires_on_disagreeing_commits() -> None:
    a = _fake_checkpoint(corpus_manifest_commit="aaaaaaaaaaaaaaaa")
    b = _fake_checkpoint(corpus_manifest_commit="bbbbbbbbbbbbbbbb")
    with pytest.raises(ValidationError, match="corpus_manifest_commit"):
        evaluation._guard_commit_consistency([a, b])


def test_guard_split_mismatch_fires_when_train_fsm_hashes_contains_a_heldout_root(corpus: dataset.FrozenCorpus) -> None:
    eval_fsm_hashes = {r.fsm_hash for r in corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)}
    heldout_root = next(iter(eval_fsm_hashes))
    fake = _fake_checkpoint(train_fsm_hashes=(heldout_root,))
    with pytest.raises(ValidationError, match="split mismatch"):
        evaluation._guard_split_mismatch([fake], eval_fsm_hashes)


def test_guard_proximity_leak_fires_when_train_near_cluster_set_intersects_eval(corpus: dataset.FrozenCorpus) -> None:
    eval_fsm_hashes = {r.fsm_hash for r in corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)}
    heldout_root = next(iter(eval_fsm_hashes))
    eval_near_cluster_ids = evaluation._near_cluster_ids_of(corpus, [heldout_root])
    # A "trained on" fsm_hash whose near_cluster_id (joined via the manifest,
    # never the checkpoint's own wrong field) collides with an eval root's.
    fake = _fake_checkpoint(train_fsm_hashes=(heldout_root,))
    with pytest.raises(ValidationError, match="proximity-cluster leak"):
        evaluation._guard_proximity_leak(corpus, [fake], eval_near_cluster_ids)


def test_real_checkpoints_pass_every_provenance_guard(corpus: dataset.FrozenCorpus, real_checkpoints) -> None:
    """The six committed HEAD checkpoints must themselves be clean -- guards
    that never fire on real data are not exercising anything."""
    evaluation._guard_stale_checkpoints(real_checkpoints)
    evaluation._guard_artifact_hashes(real_checkpoints, corpus)
    evaluation._guard_commit_consistency(real_checkpoints)
    eval_fsm_hashes = {r.fsm_hash for r in corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)}
    eval_near_cluster_ids = evaluation._near_cluster_ids_of(corpus, eval_fsm_hashes)
    evaluation._guard_split_mismatch(real_checkpoints, eval_fsm_hashes)
    evaluation._guard_proximity_leak(corpus, real_checkpoints, eval_near_cluster_ids)


def test_load_checkpoints_selects_one_head_checkpoint_per_declared_arm_and_seed(real_checkpoints) -> None:
    # One per (declared arm, model seed): six while `DECLARED_ARMS` held two
    # arms, nine since Rock 4 declared `local_window`. Asserted against the
    # constant rather than a literal, so the count and the declaration cannot
    # drift apart the way they just did.
    expected = len(evaluation.DECLARED_ARMS) * len(config.MODEL_SEEDS)
    assert len(real_checkpoints) == expected == 9
    by_arm = {arm: sorted(c.model_seed for c in real_checkpoints if c.arm == arm) for arm in evaluation.DECLARED_ARMS}
    assert by_arm == {"global": [0, 1, 2], "event_only": [0, 1, 2], "local_window": [0, 1, 2]}
    # Each arm selects its own grid winner on dev (§4.6); they are not expected
    # to agree, and global/event_only already disagreed before local_window.
    assert {c.grid_index for c in real_checkpoints if c.arm == "global"} == {7}
    assert {c.grid_index for c in real_checkpoints if c.arm == "event_only"} == {2}
    assert {c.grid_index for c in real_checkpoints if c.arm == "local_window"} == {5}


def test_load_checkpoints_raises_when_a_checkpoint_file_is_missing(tmp_path: Path) -> None:
    runs_path = tmp_path / "training_runs.json"
    runs_path.write_text(json.dumps({"arms": {"global": {"winning_grid_index": 7}, "event_only": {"winning_grid_index": 2}}}))
    empty_checkpoint_dir = tmp_path / "checkpoints"
    empty_checkpoint_dir.mkdir()
    with pytest.raises(ValidationError, match="not found"):
        evaluation._load_checkpoints(empty_checkpoint_dir, runs_path)


def test_load_checkpoints_raises_when_runs_json_is_missing_a_declared_arm(tmp_path: Path) -> None:
    runs_path = tmp_path / "training_runs.json"
    # "global" (checked first, per DECLARED_ARMS order) is the absent one, so
    # this hits the missing-arm check before any checkpoint-file lookup --
    # the other order would raise "file not found" first instead.
    runs_path.write_text(json.dumps({"arms": {"event_only": {"winning_grid_index": 2}}}))
    with pytest.raises(ValidationError, match="no entry for declared arm"):
        evaluation._load_checkpoints(tmp_path / "checkpoints", runs_path)


# ---------------------------------------------------------------------------
# Guards 7-9: NaN/Inf, MIN_HELDOUT_FSMS, both labels present.
# ---------------------------------------------------------------------------


def test_assert_no_nan_inf_catches_an_injected_nan() -> None:
    rows = [{"auroc": float("nan"), "paired_ranking_accuracy": 0.5, "mean_energy_pos": 0.0, "mean_energy_neg": 1.0}]
    with pytest.raises(ValidationError, match="non-finite"):
        evaluation._assert_no_nan_inf(rows, evaluation._DETECTION_NUMERIC_FIELDS)


def test_assert_no_nan_inf_catches_an_injected_inf() -> None:
    rows = [{"auroc": 0.5, "paired_ranking_accuracy": 0.5, "mean_energy_pos": float("inf"), "mean_energy_neg": 1.0}]
    with pytest.raises(ValidationError, match="non-finite"):
        evaluation._assert_no_nan_inf(rows, evaluation._DETECTION_NUMERIC_FIELDS)


def test_assert_min_heldout_fsms_fires_below_sixty() -> None:
    rows = [{"fsm_hash": f"h{i}", "tier": "t1"} for i in range(5)]
    with pytest.raises(ValidationError, match="MIN_HELDOUT_FSMS"):
        evaluation._assert_min_heldout_fsms(rows)


def test_assert_min_heldout_fsms_passes_at_exactly_sixty() -> None:
    rows = [{"fsm_hash": f"h{i}", "tier": "t1"} for i in range(60)]
    counts = evaluation._assert_min_heldout_fsms(rows)
    assert counts == {"test_structural_matched": 60, "t1": 60}


def test_assert_both_labels_present_fires_on_a_mono_label_cell() -> None:
    rows = [{"spec_id": "s", "tier": "t1", "arm": "global", "checkpoint_seed": 0, "n_pos": 0, "n_neg": 5}]
    with pytest.raises(ValidationError, match="missing a label"):
        evaluation._assert_both_labels_present(rows)


# ---------------------------------------------------------------------------
# FSM-macro reduction: cell -> spec (uneven tier coverage) -> root -> mean.
# ---------------------------------------------------------------------------


def test_fsm_macro_auroc_averages_tiers_per_spec_then_roots(corpus: dataset.FrozenCorpus) -> None:
    """Not every spec in the real corpus has all three tiers present in
    test_structural (measured: 99 specs have 3, 77 have 2, 4 have 1) -- the
    reduction must average whatever tiers a spec actually has, never assume
    exactly three."""
    root = next(iter(corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)))
    spec_ids = sorted(sid for sid, rec in corpus.specs.items() if rec.fsm_hash == root.fsm_hash)
    assert len(spec_ids) == 3
    s0, s1, s2 = spec_ids

    rows = [
        {"spec_id": s0, "tier": "t1", "auroc": 1.0},
        {"spec_id": s0, "tier": "t2", "auroc": 0.5},  # s0 spec-level = 0.75 (2 tiers)
        {"spec_id": s1, "tier": "t1", "auroc": 0.8},  # s1 spec-level = 0.8 (1 tier)
        {"spec_id": s2, "tier": "t3", "auroc": 0.2},  # s2 spec-level = 0.2 (1 tier)
    ]
    result = evaluation._fsm_macro_auroc(corpus, rows)
    assert result == pytest.approx((0.75 + 0.8 + 0.2) / 3)


# ---------------------------------------------------------------------------
# C1-int registry audit: rejects a mutated quadruple.
# ---------------------------------------------------------------------------


def test_audit_registry_passes_on_the_real_frozen_registry(corpus: dataset.FrozenCorpus) -> None:
    counts = evaluation._audit_registry(corpus)
    assert counts["n_quadruples"] == counts["distinct_fsm_hash"] == 30
    assert counts["l1_verdicts_opposed"] == 30
    assert counts["fsm_bit_identical"] == 30
    assert counts["dynamic_inputs_bit_identical"] == 30
    assert counts["in_test_structural"] == 30


def test_audit_registry_rejects_a_quadruple_with_x_and_y_swapped(corpus: dataset.FrozenCorpus) -> None:
    """Swapping x/y keeps both individually legal but makes the L1 verdicts
    no longer oppose -- exactly the mutation this audit exists to catch."""
    original = corpus.registry[0]
    mutated = replace(original, x=original.y, y=original.x)
    mutated_registry = tuple(mutated if q is original else q for q in corpus.registry)
    doctored_corpus = replace(corpus, registry=mutated_registry)

    with pytest.raises(ValidationError, match="audit_quadruple sub-check"):
        evaluation._audit_registry(doctored_corpus)


# ---------------------------------------------------------------------------
# intervention_root_id: deterministic, independent of registry order.
# ---------------------------------------------------------------------------


def test_intervention_root_ids_are_independent_of_registry_order(corpus: dataset.FrozenCorpus) -> None:
    baseline = evaluation._intervention_root_ids(corpus.registry)
    assert len(baseline) == 30
    assert set(baseline.values()) == {f"int{i:02d}" for i in range(30)}

    shuffled = list(corpus.registry)
    random.Random(2026).shuffle(shuffled)
    shuffled_ids = evaluation._intervention_root_ids(tuple(shuffled))

    assert shuffled_ids == baseline

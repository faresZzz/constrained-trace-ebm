"""Tests for `constrained_trace_ebm.claims` (PROTOCOL.md §3, §4.1, §4.2).

No real corpus, no checkpoints, no torch: every test builds a small synthetic
CSV in `tmp_path` and reads it back through the public loaders.
`MIN_HELDOUT_FSMS` (60) and `C1_INT_ROOT_COUNT` (30) are hard gates in the
real module, so pipeline-level tests (bootstrap, pairing, success/failure)
build a full root cohort via the `_make_*` helpers below. The one test that
checks the spec/tier reduction arithmetic calls the private reduction helpers
directly on a 2-root hand-built case, bypassing the root-count gate -- that
gate would otherwise make a small hand-checked case impossible to express.
"""

from __future__ import annotations

import csv
import json

import pytest

from constrained_trace_ebm import config
from constrained_trace_ebm.claims import (
    C1_FAILURE_TEXT,
    C1_INT_FAILURE_TEXT,
    C1_INT_ROOT_COUNT,
    C1_INT_SUCCESS_TEXT,
    C1_SUCCESS_TEXT,
    C3_FAILURE_TEXT,
    C3_SUCCESS_TEXT,
    DETECTION_COLUMNS,
    INTERVENTION_COLUMNS,
    _fsm_hash_by_spec,
    _fsm_macro_by_seed,
    c1_int_verdict,
    c1_verdict,
    c3_verdict,
    load_detection,
    load_intervention,
    run_claims,
)
from constrained_trace_ebm.validate import ValidationError

# --------------------------------------------------------------------------
# Synthetic-data builders
# --------------------------------------------------------------------------

_BASE_DETECTION_FIELDS = {
    "near_cluster_id": "cluster0",
    "n_pairs": 16,
    "n_pos": 8,
    "n_neg": 8,
    "paired_ranking_accuracy": 0.9,
    "mean_energy_pos": -1.0,
    "mean_energy_neg": 1.0,
    "checkpoint_sha256": "deadbeef",
    "config_hash": "cafebabe",
    "corpus_manifest_commit": "commit0",
}


def _detection_row(*, spec_id, tier, arm, seed, fsm_hash, auroc, split="test_structural", regime="matched"):
    row = dict(_BASE_DETECTION_FIELDS)
    row.update(
        spec_id=spec_id,
        tier=tier,
        split=split,
        regime=regime,
        arm=arm,
        checkpoint_seed=seed,
        fsm_hash=fsm_hash,
        auroc=auroc,
    )
    return row


def _write_csv(path, columns, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_detection_csv(path, rows):
    _write_csv(path, DETECTION_COLUMNS, rows)


def _make_detection_rows(
    *, n_roots, global_fn, event_fn, local_fn=None, seeds=config.MODEL_SEEDS, tiers=("t1",), specs_per_root=1
):
    """`n_roots` FSM roots, each with `specs_per_root` specs and `tiers` tier
    cells, for `global`/`event_only`/`local_window` and every seed.
    `global_fn`/`event_fn`/`local_fn` take `(root_index, spec_index, tier,
    seed)` and return an auroc.

    `local_fn` defaults to `event_fn`: `claims._ARMS` reduces all three arms
    (`c1_verdict`'s `_common_roots` check spans them), so every fixture must
    give `local_window` the same root coverage as the other two even in tests
    that have no opinion on its value -- mirroring `event_fn`'s values is an
    arbitrary but harmless choice there. Tests that DO care about
    `local_window` (C3's own tests) pass `local_fn` explicitly.
    """
    if local_fn is None:
        local_fn = event_fn
    rows = []
    for root_i in range(n_roots):
        fsm_hash = f"fsm{root_i:04d}"
        for spec_j in range(specs_per_root):
            spec_id = f"{fsm_hash}-s{spec_j}"
            for tier in tiers:
                for seed in seeds:
                    for arm, fn in (
                        ("global", global_fn),
                        ("event_only", event_fn),
                        ("local_window", local_fn),
                    ):
                        rows.append(
                            _detection_row(
                                spec_id=spec_id,
                                tier=tier,
                                arm=arm,
                                seed=seed,
                                fsm_hash=fsm_hash,
                                auroc=fn(root_i, spec_j, tier, seed),
                            )
                        )
    return rows


def _constant_c1_rows(
    *, global_value, event_value, local_value=None, n_roots=config.MIN_HELDOUT_FSMS, tiers=("t1",)
):
    if local_value is None:
        local_value = event_value
    return _make_detection_rows(
        n_roots=n_roots,
        global_fn=lambda *_: global_value,
        event_fn=lambda *_: event_value,
        local_fn=lambda *_: local_value,
        tiers=tiers,
    )


_BASE_INTERVENTION_FIELDS = {
    "horizon": 22,
    "energy_a_x": -1.0,
    "energy_a_y": 1.0,
    "energy_b_x": 1.0,
    "energy_b_y": -1.0,
    "rank_a_ok": True,
    "rank_b_ok": True,
    "checkpoint_sha256": "deadbeef",
    "config_hash": "cafebabe",
    "corpus_manifest_commit": "commit0",
}


def _intervention_row(*, root_id, seed, fsm_hash, flip, arm="global"):
    row = dict(_BASE_INTERVENTION_FIELDS)
    row.update(
        intervention_root_id=root_id,
        checkpoint_seed=seed,
        arm=arm,
        fsm_hash=fsm_hash,
        spec_a_id=f"{root_id}-A",
        spec_b_id=f"{root_id}-B",
        flip=flip,
    )
    return row


def _write_intervention_csv(path, rows):
    _write_csv(path, INTERVENTION_COLUMNS, rows)


def _make_intervention_rows(*, n_roots, flip_fn, seeds=config.MODEL_SEEDS, arm="global"):
    rows = []
    for root_i in range(n_roots):
        root_id = f"root{root_i:04d}"
        for seed in seeds:
            rows.append(
                _intervention_row(
                    root_id=root_id, seed=seed, fsm_hash=f"fsm{root_i:04d}", flip=flip_fn(root_i, seed), arm=arm
                )
            )
    return rows


# --------------------------------------------------------------------------
# Reduction arithmetic: cell -> spec -> fsm_hash differs from the flat mean
# --------------------------------------------------------------------------


def test_fsm_macro_reduction_differs_from_flat_mean(tmp_path):
    # Root FA: spec FA-0 has one tier cell (0.9); spec FA-1 has two (0.1, 0.5).
    # Root FB: spec FB-0 has two tier cells (0.6, 0.8); spec FB-1 has one (0.2).
    # Unequal cell counts per spec make the spec-then-root macro average
    # differ from the flat mean of the six raw rows.
    rows = [
        _detection_row(spec_id="FA-0", tier="t1", arm="global", seed=0, fsm_hash="FA", auroc=0.9),
        _detection_row(spec_id="FA-1", tier="t1", arm="global", seed=0, fsm_hash="FA", auroc=0.1),
        _detection_row(spec_id="FA-1", tier="t2", arm="global", seed=0, fsm_hash="FA", auroc=0.5),
        _detection_row(spec_id="FB-0", tier="t1", arm="global", seed=0, fsm_hash="FB", auroc=0.6),
        _detection_row(spec_id="FB-0", tier="t2", arm="global", seed=0, fsm_hash="FB", auroc=0.8),
        _detection_row(spec_id="FB-1", tier="t1", arm="global", seed=0, fsm_hash="FB", auroc=0.2),
    ]
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    loaded = load_detection(path)

    fsm_hash_by_spec = _fsm_hash_by_spec(loaded)
    macro_by_seed = _fsm_macro_by_seed(loaded, "global", fsm_hash_by_spec)

    # Hand-computed: spec means FA-0=0.9, FA-1=0.3, FB-0=0.7, FB-1=0.2.
    # Root means: FA=mean(0.9,0.3)=0.6, FB=mean(0.7,0.2)=0.45.
    assert macro_by_seed[0]["FA"] == pytest.approx(0.6)
    assert macro_by_seed[0]["FB"] == pytest.approx(0.45)

    fsm_macro_average = sum(macro_by_seed[0].values()) / len(macro_by_seed[0])
    flat_mean = sum(r["auroc"] for r in loaded) / len(loaded)
    assert fsm_macro_average == pytest.approx(0.525)
    assert flat_mean == pytest.approx(31 / 60)
    assert fsm_macro_average != pytest.approx(flat_mean)


# --------------------------------------------------------------------------
# Median over seeds, not mean
# --------------------------------------------------------------------------


def test_c1_int_point_estimate_is_median_not_mean(tmp_path):
    n = C1_INT_ROOT_COUNT  # 30, divides evenly into the three rates below
    seed_rates = {0: 0.2, 1: 0.9, 2: 1.0}

    def flip_fn(root_i, seed):
        return root_i < round(seed_rates[seed] * n)

    rows = _make_intervention_rows(n_roots=n, flip_fn=flip_fn)
    path = tmp_path / "intervention.csv"
    _write_intervention_csv(path, rows)
    verdict = c1_int_verdict(load_intervention(path))

    assert verdict["per_seed_flip_rate"]["0"] == pytest.approx(0.2)
    assert verdict["per_seed_flip_rate"]["1"] == pytest.approx(0.9)
    assert verdict["per_seed_flip_rate"]["2"] == pytest.approx(1.0)
    assert verdict["point_estimate"] == pytest.approx(0.9)  # median, not mean (0.7)


# --------------------------------------------------------------------------
# Bootstrap determinism
# --------------------------------------------------------------------------


def test_bootstrap_is_deterministic_across_runs(tmp_path):
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS,
        global_fn=lambda root_i, *_: 0.5 + 0.003 * root_i,
        event_fn=lambda root_i, *_: 0.5 + 0.001 * root_i,
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)

    verdict1 = c1_verdict(load_detection(path))
    verdict2 = c1_verdict(load_detection(path))
    assert verdict1 == verdict2


def test_bootstrap_bound_exact_on_degenerate_input(tmp_path):
    # Every root carries the same (dyadic, exactly representable) value per
    # arm, so every bootstrap replicate equals that value exactly and the
    # percentile bound must equal it exactly too -- no sampling variance to
    # average away.
    rows = _constant_c1_rows(global_value=0.5, event_value=0.25)
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c1_verdict(load_detection(path))

    g = verdict["arms"]["global"]
    assert g["lower_bound"] == 0.5
    assert g["upper_bound"] == 0.5
    assert g["point_estimate"] == 0.5

    c = verdict["arms"]["event_only"]
    assert c["lower_bound"] == 0.25
    assert c["upper_bound"] == 0.25
    assert c["point_estimate"] == 0.25


# --------------------------------------------------------------------------
# Pairing and one-sided direction
# --------------------------------------------------------------------------


def test_c1_pairing_uses_shared_bootstrap_indices_and_bounds_bracket_point(tmp_path):
    def value_fn(root_i, *_):
        return 0.5 + 0.005 * root_i  # real variance across roots

    rows = _make_detection_rows(n_roots=config.MIN_HELDOUT_FSMS, global_fn=value_fn, event_fn=value_fn)
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c1_verdict(load_detection(path))

    g, c = verdict["arms"]["global"], verdict["arms"]["event_only"]
    # Identical per-root values on both arms: if the bootstrap drew
    # independent indices per arm, these percentile bounds would not match
    # bit-for-bit. They do, because §3 pairing shares one index draw.
    assert g["lower_bound"] == c["lower_bound"]
    assert g["upper_bound"] == c["upper_bound"]
    # One-sided direction, on this same non-degenerate input.
    assert g["lower_bound"] < g["point_estimate"] < g["upper_bound"]


# --------------------------------------------------------------------------
# Success/failure inequalities and frozen wording
# --------------------------------------------------------------------------


def test_c1_fails_when_hurdle_not_cleared_even_with_adequate_gain(tmp_path):
    # control constant 0.50 -> upper_bound 0.50 -> hurdle = max(0.75, 0.50) = 0.75.
    # global constant 0.70 is clearly below the 0.75 hurdle (margin 0.05).
    # gain = 0.70 - 0.50 = 0.20, clearly over the 0.10 minimum -- gain alone would pass.
    rows = _constant_c1_rows(global_value=0.70, event_value=0.50)
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c1_verdict(load_detection(path))

    assert verdict["success_conditions"]["lower_bound_exceeds_hurdle"] is False
    assert verdict["success_conditions"]["point_gain_meets_minimum"] is True
    assert verdict["success"] is False
    assert verdict["verdict_text"] == C1_FAILURE_TEXT


def test_c1_fails_when_gain_below_minimum_even_with_hurdle_cleared(tmp_path):
    # control constant 0.85 -> hurdle = max(0.75, 0.85) = 0.85.
    # global constant 0.90 clears the hurdle (margin 0.05).
    # gain = 0.90 - 0.85 = 0.05, clearly under the 0.10 minimum.
    rows = _constant_c1_rows(global_value=0.90, event_value=0.85)
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c1_verdict(load_detection(path))

    assert verdict["success_conditions"]["lower_bound_exceeds_hurdle"] is True
    assert verdict["success_conditions"]["point_gain_meets_minimum"] is False
    assert verdict["success"] is False
    assert verdict["verdict_text"] == C1_FAILURE_TEXT


def test_c1_succeeds_when_both_conditions_clear(tmp_path):
    # control constant 0.70 -> hurdle = max(0.75, 0.70) = 0.75.
    # global constant 0.90 clears both the hurdle (margin 0.15) and the gain (0.20).
    rows = _constant_c1_rows(global_value=0.90, event_value=0.70)
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c1_verdict(load_detection(path))

    assert verdict["success"] is True
    assert verdict["verdict_text"] == C1_SUCCESS_TEXT


def test_c1_int_fails_at_exact_hurdle(tmp_path):
    # 15/30 roots flip, for every seed: the flip rate (point estimate) is
    # exactly 0.5, but individual roots differ (15 flip, 15 don't) so the
    # bootstrap has genuine spread and its lower bound sits below 0.5 -- which
    # is exactly the frozen inequality's point: a 50% empirical rate is not
    # enough to certify, one-sided at 95%, that the true rate exceeds 50%.
    n = C1_INT_ROOT_COUNT
    half = n // 2

    def flip_fn(root_i, seed):
        return root_i < half

    rows = _make_intervention_rows(n_roots=n, flip_fn=flip_fn)
    path = tmp_path / "intervention.csv"
    _write_intervention_csv(path, rows)
    verdict = c1_int_verdict(load_intervention(path))

    assert verdict["point_estimate"] == 0.5
    assert verdict["lower_bound"] < 0.5
    assert verdict["success"] is False
    assert verdict["verdict_text"] == C1_INT_FAILURE_TEXT


def test_c1_int_succeeds_above_hurdle(tmp_path):
    n = C1_INT_ROOT_COUNT
    threshold = round(0.7 * n)

    def flip_fn(root_i, seed):
        return root_i < threshold

    rows = _make_intervention_rows(n_roots=n, flip_fn=flip_fn)
    path = tmp_path / "intervention.csv"
    _write_intervention_csv(path, rows)
    verdict = c1_int_verdict(load_intervention(path))

    assert verdict["lower_bound"] > 0.5
    assert verdict["success"] is True
    assert verdict["verdict_text"] == C1_INT_SUCCESS_TEXT


# --------------------------------------------------------------------------
# Schema validation
# --------------------------------------------------------------------------


def _valid_detection_rows(n=2):
    return [
        _detection_row(spec_id=f"S{i}", tier="t1", arm="global", seed=0, fsm_hash=f"F{i}", auroc=0.8)
        for i in range(n)
    ]


def test_load_detection_rejects_missing_column(tmp_path):
    rows = _valid_detection_rows()
    columns = [c for c in DETECTION_COLUMNS if c != "n_pairs"]
    for row in rows:
        row.pop("n_pairs")
    path = tmp_path / "detection.csv"
    _write_csv(path, columns, rows)
    with pytest.raises(ValidationError):
        load_detection(path)


def test_load_detection_rejects_reordered_columns(tmp_path):
    rows = _valid_detection_rows()
    columns = list(DETECTION_COLUMNS)
    columns[0], columns[1] = columns[1], columns[0]  # spec_id/tier swapped
    path = tmp_path / "detection.csv"
    _write_csv(path, columns, rows)
    with pytest.raises(ValidationError):
        load_detection(path)


def test_load_detection_rejects_duplicate_key(tmp_path):
    row = _detection_row(spec_id="S0", tier="t1", arm="global", seed=0, fsm_hash="F0", auroc=0.8)
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, [row, dict(row)])
    with pytest.raises(ValidationError):
        load_detection(path)


def test_load_detection_rejects_nan(tmp_path):
    rows = _valid_detection_rows(n=1)
    rows[0]["auroc"] = "nan"
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    with pytest.raises(ValidationError):
        load_detection(path)


def test_load_intervention_rejects_non_strict_boolean(tmp_path):
    row = _intervention_row(root_id="R0", seed=0, fsm_hash="F0", flip=True)
    row["flip"] = 1  # not the literal "True"/"False" string
    path = tmp_path / "intervention.csv"
    _write_intervention_csv(path, [row])
    with pytest.raises(ValidationError):
        load_intervention(path)


# --------------------------------------------------------------------------
# MIN_HELDOUT_FSMS / C1_INT_ROOT_COUNT guards
# --------------------------------------------------------------------------


def test_c1_min_heldout_fsms_guard_fires(tmp_path):
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS - 1, global_fn=lambda *_: 0.8, event_fn=lambda *_: 0.8
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    with pytest.raises(ValidationError):
        c1_verdict(load_detection(path))


def test_c1_int_root_count_guard_fires(tmp_path):
    rows = _make_intervention_rows(n_roots=C1_INT_ROOT_COUNT - 1, flip_fn=lambda i, s: True)
    path = tmp_path / "intervention.csv"
    _write_intervention_csv(path, rows)
    with pytest.raises(ValidationError):
        c1_int_verdict(load_intervention(path))


def test_c1_int_rejects_non_global_arm(tmp_path):
    rows = _make_intervention_rows(n_roots=C1_INT_ROOT_COUNT, flip_fn=lambda i, s: True, arm="not_global")
    path = tmp_path / "intervention.csv"
    _write_intervention_csv(path, rows)
    with pytest.raises(ValidationError):
        c1_int_verdict(load_intervention(path))


def test_c1_root_mismatch_between_arms_raises(tmp_path):
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS, global_fn=lambda *_: 0.8, event_fn=lambda *_: 0.6
    )
    # Drop one event_only root's rows entirely so the two arms' contributing
    # fsm_hash sets no longer agree.
    rows = [r for r in rows if not (r["arm"] == "event_only" and r["fsm_hash"] == "fsm0000")]
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    with pytest.raises(ValidationError):
        c1_verdict(load_detection(path))


# --------------------------------------------------------------------------
# C3: paired delta bootstrap, per-tier ventilation, oracle fixtures
# --------------------------------------------------------------------------


def test_c3_per_tier_ventilation_known_by_hand(tmp_path):
    # Constant-per-tier values (root/seed-invariant), distinct per tier so no
    # two tiers could pass by an index mix-up: t1 delta=0.35, t2 delta=0.20,
    # t3 delta=0.15 (the headline). Degenerate data (zero variance across
    # roots and seeds) collapses the bootstrap to a point mass, so the
    # headline lower/upper bound must equal the point estimate exactly.
    def global_fn(_root, _spec, tier, _seed):
        return {"t1": 0.90, "t2": 0.80, "t3": 0.75}[tier]

    def local_fn(_root, _spec, tier, _seed):
        return {"t1": 0.55, "t2": 0.60, "t3": 0.60}[tier]

    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS, global_fn=global_fn, event_fn=global_fn, local_fn=local_fn,
        tiers=("t1", "t2", "t3"),
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c3_verdict(load_detection(path))

    t1, t2, t3 = verdict["per_tier"]["t1"], verdict["per_tier"]["t2"], verdict["per_tier"]["t3"]
    assert t1["global"] == pytest.approx(0.90) and t1["local_window"] == pytest.approx(0.55)
    assert t1["delta"] == pytest.approx(0.35)
    assert t2["global"] == pytest.approx(0.80) and t2["local_window"] == pytest.approx(0.60)
    assert t2["delta"] == pytest.approx(0.20)
    assert t3["global"] == pytest.approx(0.75) and t3["local_window"] == pytest.approx(0.60)
    assert t3["delta"] == pytest.approx(0.15)
    for tier_entry in (t1, t2, t3):
        assert tier_entry["n_contributing_fsm_hash"] == {"global": 60, "local_window": 60}

    # The headline (T3-only) reduction must agree with per_tier["t3"].
    delta = verdict["delta_global_minus_local_window"]
    assert delta["point_estimate"] == pytest.approx(0.15)
    assert delta["lower_bound"] == delta["upper_bound"] == pytest.approx(0.15)  # degenerate: no spread
    assert verdict["n_contributing_fsm_hash"] == 60
    assert verdict["success"] is True
    assert verdict["verdict_text"] == C3_SUCCESS_TEXT


def test_c3_pairing_uses_shared_bootstrap_indices(tmp_path):
    # Real per-root variance, but global and local_window see the IDENTICAL
    # function -- so if (and only if) both arms resample the same root
    # indices at every replicate, global_replicates - local_replicates is
    # exactly the zero vector and the delta bound collapses to bit-exact 0.0.
    # An unpaired implementation (independent index draws per arm) would
    # almost surely NOT cancel exactly here, since resampling 60 varying
    # values independently on each side essentially never yields the same
    # per-replicate mean.
    def value_fn(root_i, *_):
        return 0.5 + 0.005 * root_i

    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS, global_fn=value_fn, event_fn=value_fn, local_fn=value_fn,
        tiers=("t3",),
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c3_verdict(load_detection(path))

    delta = verdict["delta_global_minus_local_window"]
    assert delta["point_estimate"] == 0.0
    assert delta["lower_bound"] == 0.0
    assert delta["upper_bound"] == 0.0
    assert verdict["success"] is False  # 0.0 < the 0.10 minimum


def test_c3_fails_when_lower_bound_below_minimum(tmp_path):
    # Constant delta 0.05, clearly under the 0.10 minimum -- mirrors the real
    # T3 result's shape (a thin, sub-threshold gain), not just the boundary.
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS,
        global_fn=lambda *_: 0.60,
        event_fn=lambda *_: 0.60,
        local_fn=lambda *_: 0.55,
        tiers=("t3",),
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c3_verdict(load_detection(path))

    assert verdict["success_conditions"]["lower_bound_meets_minimum"] is False
    assert verdict["success"] is False
    assert verdict["verdict_text"] == C3_FAILURE_TEXT


def test_c3_succeeds_when_lower_bound_meets_minimum(tmp_path):
    # Constant delta 0.15, clearly over the 0.10 minimum.
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS,
        global_fn=lambda *_: 0.70,
        event_fn=lambda *_: 0.70,
        local_fn=lambda *_: 0.55,
        tiers=("t3",),
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    verdict = c3_verdict(load_detection(path))

    assert verdict["success_conditions"]["lower_bound_meets_minimum"] is True
    assert verdict["success"] is True
    assert verdict["verdict_text"] == C3_SUCCESS_TEXT


def test_c3_min_heldout_fsms_guard_fires(tmp_path):
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS - 1,
        global_fn=lambda *_: 0.8,
        event_fn=lambda *_: 0.8,
        local_fn=lambda *_: 0.6,
        tiers=("t3",),
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    with pytest.raises(ValidationError):
        c3_verdict(load_detection(path))


def test_c3_raises_when_no_t3_rows(tmp_path):
    # 60 roots, but only t1/t2 cells -- C1's headline pools every tier, so
    # this fixture would satisfy c1_verdict; C3 is T3-only by PROTOCOL.md
    # §4.3, so it must reject this input, not silently fall back to t1/t2.
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS,
        global_fn=lambda *_: 0.8,
        event_fn=lambda *_: 0.8,
        local_fn=lambda *_: 0.6,
        tiers=("t1", "t2"),
    )
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    with pytest.raises(ValidationError):
        c3_verdict(load_detection(path))


def test_c3_root_mismatch_between_arms_raises(tmp_path):
    rows = _make_detection_rows(
        n_roots=config.MIN_HELDOUT_FSMS,
        global_fn=lambda *_: 0.8,
        event_fn=lambda *_: 0.8,
        local_fn=lambda *_: 0.6,
        tiers=("t3",),
    )
    # Drop one local_window root's T3 rows entirely so the two arms'
    # contributing fsm_hash sets no longer agree.
    rows = [r for r in rows if not (r["arm"] == "local_window" and r["fsm_hash"] == "fsm0000")]
    path = tmp_path / "detection.csv"
    _write_detection_csv(path, rows)
    with pytest.raises(ValidationError):
        c3_verdict(load_detection(path))


# --------------------------------------------------------------------------
# run_claims
# --------------------------------------------------------------------------


def test_run_claims_writes_json_and_returns_matching_dict(tmp_path):
    # tiers=("t3",): run_claims now also computes c3_verdict, which requires
    # at least one t3 row -- c1_verdict itself is tier-agnostic, so a single
    # tier suffices for both.
    detection_rows = _constant_c1_rows(global_value=0.85, event_value=0.60, tiers=("t3",))
    intervention_rows = _make_intervention_rows(n_roots=C1_INT_ROOT_COUNT, flip_fn=lambda i, s: True)
    _write_detection_csv(tmp_path / "detection.csv", detection_rows)
    _write_intervention_csv(tmp_path / "intervention.csv", intervention_rows)

    result = run_claims(results_dir=tmp_path)

    out_path = tmp_path / "claims_rock3.json"
    assert out_path.exists()
    text = out_path.read_text()
    assert text.endswith("\n")
    assert json.loads(text) == result
    assert result["c1"]["success"] is True
    assert result["c1_int"]["success"] is True
    # local_window defaults to event_value (0.60) here, so C3's delta is the
    # same 0.25 as C1's gain -- run_claims wires c3_verdict in alongside c1/c1_int.
    assert result["c3"]["claim"] == "C3"
    assert result["c3"]["success"] is True
    assert result["c3"]["delta_global_minus_local_window"]["point_estimate"] == pytest.approx(0.25)


def test_run_claims_reproduction_gap_absent_when_run_config_missing(tmp_path):
    detection_rows = _constant_c1_rows(global_value=0.8, event_value=0.8, tiers=("t3",))
    intervention_rows = _make_intervention_rows(n_roots=C1_INT_ROOT_COUNT, flip_fn=lambda i, s: False)
    _write_detection_csv(tmp_path / "detection.csv", detection_rows)
    _write_intervention_csv(tmp_path / "intervention.csv", intervention_rows)

    result = run_claims(results_dir=tmp_path)
    assert result["reproduction_check"]["max_abs_reproduction_gap"] is None
    assert result["reproduction_check"]["source"] is None
    assert "note" in result["reproduction_check"]


def test_run_claims_reproduction_gap_present(tmp_path):
    detection_rows = _constant_c1_rows(global_value=0.85, event_value=0.60, tiers=("t3",))
    intervention_rows = _make_intervention_rows(n_roots=C1_INT_ROOT_COUNT, flip_fn=lambda i, s: True)
    _write_detection_csv(tmp_path / "detection.csv", detection_rows)
    _write_intervention_csv(tmp_path / "intervention.csv", intervention_rows)

    c1 = c1_verdict(load_detection(tmp_path / "detection.csv"))
    recomputed = c1["arms"]["global"]["per_seed_macro_auroc"]
    recorded = {
        "point_estimates": {
            "global": {"0": recomputed["0"] + 0.02, "1": recomputed["1"], "2": recomputed["2"]},
            "event_only": dict(c1["arms"]["event_only"]["per_seed_macro_auroc"]),
        }
    }
    (tmp_path / "detection.run_config.json").write_text(json.dumps(recorded))

    result = run_claims(results_dir=tmp_path)
    assert result["reproduction_check"]["max_abs_reproduction_gap"] == pytest.approx(0.02)
    assert result["reproduction_check"]["source"] == str(tmp_path / "detection.run_config.json")

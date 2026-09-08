"""Tests for the Rock 5 (C4/C5/C6) additions to `constrained_trace_ebm.claims`
(PROTOCOL.md §3, §6.1-§6.3).

No real corpus, no checkpoints, no torch: every test builds a small synthetic
`synthesis.csv` in `tmp_path`, using `SYNTHESIS_COLUMNS` imported from
`synthesis.py` itself (so the fixture schema cannot drift from the frozen
registry), and reads it back through `claims.load_synthesis`. Unlike
`MIN_HELDOUT_FSMS` for C1/C2/C3, Rock 5's headline strata are never
hard-gated below 60 roots -- they are flagged (`below_root_floor`) -- so most
fixtures here use far fewer than 60 roots; only the flag-boundary test cares
about the exact number 60.
"""

from __future__ import annotations

import csv

import pytest

from constrained_trace_ebm import config
from constrained_trace_ebm.claims import (
    ROCK5_BOOTSTRAP_STREAM,
    _best_of_instance_values,
    _fsm_hash_by_spec,
    _median_ratio,
    _n_ratio_instances,
    _point_estimate_from_macro,
    _pooled_median_ratio,
    _rock5_bootstrap_estimate,
    _rock5_instance_values,
    _rock5_macro_by_seed,
    _spec_by_instance,
    c4_verdict,
    c5_verdict,
    c6_verdict,
    load_synthesis,
    run_rock5_claims,
)
from constrained_trace_ebm.synthesis import SYNTHESIS_COLUMNS
from constrained_trace_ebm.validate import ValidationError

# --------------------------------------------------------------------------
# Synthetic-data builders
# --------------------------------------------------------------------------

_BASE_REPAIR_FIELDS = {
    "near_cluster_id": 0,
    "start_prior_hash": "hash0",
    "budget_feu": 300,
    "feu_spent": 300,
    "forwards": 100,
    "backwards": 100,
    "candidates": 0,
    "population": "",
    "elites": "",
    "iterations": "",
    "restarts": 0,
    "stop_rule": "budget_exhausted",
    "selected_score": 0.0,
    "snapped_trace_hash": "hash1",
    "derived_states_hash": "hash2",
    "l1_valid": True,
    "goal_reached": "",
    "constraint_violated": "",
    "len_found": "",
    "len_opt": "",
    "plan_length_ratio": "",
    "wall_seconds": 0.01,
    "oracle_calls": 1,
    "model_hash": "modelhash",
    "config_hash": "confighash",
    "dataset_manifest_hash": "manifesthash",
    "run_config_hash": "",
}

_BASE_PLANNING_FIELDS = {
    "near_cluster_id": 0,
    "tier": "",
    "d_opt_stratum": "",
    "start_prior_hash": "hash0",
    "edit_radius": "",
    "budget_feu": 300,
    "feu_spent": 300,
    "forwards": 100,
    "backwards": 100,
    "candidates": 0,
    "population": "",
    "elites": "",
    "iterations": "",
    "restarts": 0,
    "stop_rule": "budget_exhausted",
    "selected_score": 0.0,
    "snapped_trace_hash": "hash1",
    "derived_states_hash": "hash2",
    "l1_valid": True,
    "d_found": "",
    "d_opt": "",
    "edit_ratio": "",
    "wall_seconds": 0.01,
    "oracle_calls": 2,
    "model_hash": "modelhash",
    "config_hash": "confighash",
    "dataset_manifest_hash": "manifesthash",
    "run_config_hash": "",
}


def _repair_row(
    *, instance_id, objective, search, checkpoint_seed, search_seed, fsm_hash, spec_id, tier, d_opt,
    d_found, success, horizon=14, edit_radius=3,
):
    row = dict(_BASE_REPAIR_FIELDS)
    row.update(
        task="repair", instance_id=instance_id, objective=objective, search=search,
        checkpoint_seed=checkpoint_seed, search_seed=search_seed, fsm_hash=fsm_hash,
        spec_id=spec_id, tier=tier, horizon=horizon, d_opt_stratum=d_opt, edit_radius=edit_radius,
        success=success, d_found=d_found, d_opt=d_opt,
        edit_ratio=(d_found / d_opt) if success else "",
    )
    return row


def _planning_row(
    *, instance_id, objective, search, checkpoint_seed, search_seed, fsm_hash, spec_id, horizon,
    len_opt, len_found, success,
):
    row = dict(_BASE_PLANNING_FIELDS)
    row.update(
        task="planning", instance_id=instance_id, objective=objective, search=search,
        checkpoint_seed=checkpoint_seed, search_seed=search_seed, fsm_hash=fsm_hash,
        spec_id=spec_id, horizon=horizon, success=success, goal_reached=success,
        constraint_violated=not success, len_found=len_found, len_opt=len_opt,
        plan_length_ratio=(len_found / len_opt) if success else "",
    )
    return row


def _write_synthesis_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SYNTHESIS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _load(tmp_path, rows, name="synthesis.csv"):
    path = tmp_path / name
    _write_synthesis_csv(path, rows)
    return load_synthesis(path)


_TIERS = ("t1", "t2", "t3")
_D_OPTS = (1, 2, 3)
_TIER_INDEX = {"t1": 0, "t2": 1, "t3": 2}


def _make_c4_c5_rows(*, n_roots, gradient_fn, random_fn, cem_fn, seeds=config.MODEL_SEEDS):
    """One instance per (root, tier, d_opt) cell -- covers every tier and
    every d_opt stratum so `c4_verdict`/`c5_verdict`'s ventilation loops never
    hit an empty bucket. `*_fn(root_i, tier, d_opt) -> bool` decides every
    search_seed/checkpoint_seed replicate's success identically (deterministic
    per instance), so instance-level means are always exactly 0.0 or 1.0.
    """
    rows = []
    for root_i in range(n_roots):
        fsm_hash = f"fsm{root_i:04d}"
        for tier in _TIERS:
            for d_opt in _D_OPTS:
                spec_id = f"{fsm_hash}-{tier}-d{d_opt}"
                instance_id = f"{spec_id}:inst"
                for objective, search, fn in (
                    ("l3_margin", "gradient", gradient_fn),
                    ("l3_margin", "random", random_fn),
                    ("l3_margin", "cem", cem_fn),
                ):
                    success = fn(root_i, tier, d_opt)
                    for seed in seeds:
                        for search_seed in (0, 1, 2):
                            rows.append(
                                _repair_row(
                                    instance_id=instance_id, objective=objective, search=search,
                                    checkpoint_seed=str(seed), search_seed=search_seed,
                                    fsm_hash=fsm_hash, spec_id=spec_id, tier=tier, d_opt=d_opt,
                                    d_found=(1 if success else 3), success=success,
                                )
                            )
    return rows


def _make_planning_rows(*, n_roots, gradient_fn, seeds=config.MODEL_SEEDS, horizons=(14, 22, 30)):
    rows = []
    for root_i in range(n_roots):
        fsm_hash = f"fsm{root_i:04d}"
        for horizon in horizons:
            spec_id = f"{fsm_hash}-h{horizon}"
            instance_id = f"{spec_id}:inst"
            success = gradient_fn(root_i, horizon)
            for seed in seeds:
                for search_seed in (0, 1, 2):
                    rows.append(
                        _planning_row(
                            instance_id=instance_id, objective="l3_margin", search="gradient",
                            checkpoint_seed=str(seed), search_seed=search_seed, fsm_hash=fsm_hash,
                            spec_id=spec_id, horizon=horizon, len_opt=4,
                            len_found=(4 if success else ""), success=success,
                        )
                    )
    return rows


def _uniform_repair_rows(*, n_roots, instances_per_root_fn, value_fn):
    """Every instance/search_seed/checkpoint_seed of root `i` gets the same
    `value_fn(i)` outcome, so the root's reduced value is `value_fn(i)`
    exactly, by construction -- for bootstrap-unit tests that don't care
    about the instance/spec layers' own arithmetic (that's test 1's job)."""
    rows = []
    for root_i in range(n_roots):
        fsm_hash = f"fsm{root_i:04d}"
        success = value_fn(root_i)
        for inst_i in range(instances_per_root_fn(root_i)):
            spec_id = f"{fsm_hash}-s{inst_i}"
            instance_id = f"{spec_id}:inst"
            for seed in config.MODEL_SEEDS:
                for search_seed in (0, 1, 2):
                    rows.append(
                        _repair_row(
                            instance_id=instance_id, objective="l3_margin", search="gradient",
                            checkpoint_seed=str(seed), search_seed=search_seed, fsm_hash=fsm_hash,
                            spec_id=spec_id, tier="t1", d_opt=1,
                            d_found=(1 if success else 3), success=success,
                        )
                    )
    return rows


# --------------------------------------------------------------------------
# 1. Reduction is instance -> spec -> fsm_hash
# --------------------------------------------------------------------------


def test_reduction_is_instance_then_spec_then_root(tmp_path):
    # Root RA: 1 spec, 4 instances. Root RB: 4 specs, 1 instance each. Both
    # roots reuse the SAME four (replicate-count, outcome) pairs, so the two
    # root shapes are the only thing that differs between them. Two
    # instances get 1 search_seed row (succeeds), two get 3 rows (fails) --
    # an uneven row count per instance, so a flat per-row mean is pulled
    # toward the low-value instances relative to a correct
    # mean-per-instance-first reduction.
    pattern = [(1, True), (1, True), (3, False), (3, False)]
    rows = []
    for inst_i, (n_replicates, succeeds) in enumerate(pattern):
        instance_id = f"RA-i{inst_i}"
        for search_seed in range(n_replicates):
            rows.append(
                _repair_row(
                    instance_id=instance_id, objective="l3_margin", search="gradient",
                    checkpoint_seed="0", search_seed=search_seed, fsm_hash="RA", spec_id="RA-s0",
                    tier="t1", d_opt=1, d_found=(1 if succeeds else 3), success=succeeds,
                )
            )
    for spec_i, (n_replicates, succeeds) in enumerate(pattern):
        instance_id = f"RB-i{spec_i}"
        for search_seed in range(n_replicates):
            rows.append(
                _repair_row(
                    instance_id=instance_id, objective="l3_margin", search="gradient",
                    checkpoint_seed="0", search_seed=search_seed, fsm_hash="RB", spec_id=f"RB-s{spec_i}",
                    tier="t1", d_opt=1, d_found=(1 if succeeds else 3), success=succeeds,
                )
            )

    loaded = _load(tmp_path, rows)
    spec_by_instance = _spec_by_instance(loaded)
    fsm_hash_by_spec = _fsm_hash_by_spec(loaded)
    macro = _rock5_macro_by_seed(_rock5_instance_values(loaded), spec_by_instance, fsm_hash_by_spec)

    # Hand-computed: each instance's own mean (over its search_seed
    # replicates) is exactly 1.0 or 0.0 -> instance means [1.0, 1.0, 0.0, 0.0]
    # on both roots.
    # RA: one spec -> spec mean = mean(1,1,0,0) = 0.5 -> root RA = 0.5.
    # RB: four specs of one instance each -> spec means = [1,1,0,0] ->
    #     root RB = mean(1,1,0,0) = 0.5.
    assert macro[0]["RA"] == pytest.approx(0.5)
    assert macro[0]["RB"] == pytest.approx(0.5)

    # The naive reading -- flatly averaging every raw row, skipping the
    # instance-level mean -- is wrong on both roots: 8 rows per root, only 2
    # succeed (the two 1-replicate instances), giving 2/8 = 0.25, not 0.5.
    naive_ra = sum(1.0 if r["success"] else 0.0 for r in loaded if r["fsm_hash"] == "RA")
    naive_ra /= sum(1 for r in loaded if r["fsm_hash"] == "RA")
    naive_rb = sum(1.0 if r["success"] else 0.0 for r in loaded if r["fsm_hash"] == "RB")
    naive_rb /= sum(1 for r in loaded if r["fsm_hash"] == "RB")
    assert naive_ra == pytest.approx(0.25)
    assert naive_rb == pytest.approx(0.25)
    assert macro[0]["RA"] != pytest.approx(naive_ra)
    assert macro[0]["RB"] != pytest.approx(naive_rb)


# --------------------------------------------------------------------------
# 2. Bootstrapping resamples ROOTS, not instances
# --------------------------------------------------------------------------


def test_bootstrap_resamples_roots_not_instances(tmp_path):
    def instances_per_root(root_i):
        return 1 if root_i < 30 else 3  # uneven instance count per root

    rows = _uniform_repair_rows(n_roots=60, instances_per_root_fn=instances_per_root, value_fn=lambda i: True)
    loaded = _load(tmp_path, rows)
    spec_by_instance = _spec_by_instance(loaded)
    fsm_hash_by_spec = _fsm_hash_by_spec(loaded)
    est = _rock5_bootstrap_estimate(loaded, spec_by_instance, fsm_hash_by_spec, stream_label=ROCK5_BOOTSTRAP_STREAM)

    total_instances = 30 * 1 + 30 * 3  # 120
    assert est["n_contributing_fsm_hash"] == 60
    assert est["n_contributing_fsm_hash"] != total_instances
    assert est["lower_bound"] == est["upper_bound"] == est["point_estimate"] == pytest.approx(1.0)

    # One root now fails everything; every other root is unchanged.
    rows_deviant = _uniform_repair_rows(
        n_roots=60, instances_per_root_fn=instances_per_root, value_fn=lambda i: i != 0
    )
    loaded_deviant = _load(tmp_path, rows_deviant, name="synthesis_deviant.csv")
    spec_by_instance_d = _spec_by_instance(loaded_deviant)
    fsm_hash_by_spec_d = _fsm_hash_by_spec(loaded_deviant)
    est_deviant = _rock5_bootstrap_estimate(
        loaded_deviant, spec_by_instance_d, fsm_hash_by_spec_d, stream_label=ROCK5_BOOTSTRAP_STREAM
    )

    # Hand-computed: point estimate = mean over 60 roots of {0 for root0, 1
    # otherwise} = 59/60, regardless of root0 having only 1 instance versus
    # some other root's 3 -- confirming the unit is the ROOT, not the
    # instance (a genuinely instance-weighted pool would not land on 59/60).
    assert est_deviant["point_estimate"] == pytest.approx(59 / 60)
    assert est_deviant["lower_bound"] < est_deviant["point_estimate"]
    assert est_deviant["lower_bound"] < est["lower_bound"]  # interval widened vs. the degenerate case


# --------------------------------------------------------------------------
# 3. C5's best-of is chosen INSIDE the resample (per instance), not outside
#    (per arm). The most important test in this file.
# --------------------------------------------------------------------------


def test_c5_best_of_chosen_inside_resample_not_outside(tmp_path):
    def cell_index(root_i, tier, d_opt):
        return root_i * 9 + _TIER_INDEX[tier] * 3 + (d_opt - 1)

    def random_wins(root_i, tier, d_opt):
        return cell_index(root_i, tier, d_opt) % 2 == 0

    def cem_wins(root_i, tier, d_opt):
        return not random_wins(root_i, tier, d_opt)

    # random wins exactly half the (root, tier, d_opt) cells, CEM the other
    # half (9 of 18 each, since 2 roots x 9 cells = 18, evenly split).
    # gradient mirrors random's own pattern, so its own macro average (0.5)
    # is directly comparable to random/CEM's own individual averages.
    rows = _make_c4_c5_rows(n_roots=2, gradient_fn=random_wins, random_fn=random_wins, cem_fn=cem_wins)
    loaded = _load(tmp_path, rows)
    verdict = c5_verdict(loaded)

    gradient_point = verdict["headline"]["gradient"]["point_estimate"]
    best_of_point = verdict["headline"]["best_of_random_cem"]["point_estimate"]
    assert gradient_point == pytest.approx(0.5)
    # Correct ("inside the loop"): max(random, cem) taken PER INSTANCE, and
    # in this fixture exactly one of the two always wins each instance, so
    # every instance's best-of value is 1.0 and the macro average is 1.0.
    assert best_of_point == pytest.approx(1.0)

    delta_correct = gradient_point - best_of_point  # 0.5 - 1.0 = -0.5
    # The rejected reading ("outside the loop"): reduce random and CEM to
    # their OWN macro averages first (0.5 each, since each wins exactly half
    # the instances), THEN take max of the two scalars -> 0.5, understating
    # the comparator's true best-of strength.
    naive_best_of = 0.5
    delta_naive = gradient_point - naive_best_of  # 0.5 - 0.5 = 0.0

    assert delta_naive > delta_correct, (
        f"outside-the-loop delta {delta_naive} must exceed the correct inside-the-loop delta {delta_correct}"
    )
    assert verdict["delta_gradient_minus_best_of"]["point_estimate"] == pytest.approx(delta_correct)
    assert verdict["delta_gradient_minus_best_of"]["point_estimate"] != pytest.approx(delta_naive)


def test_best_of_instance_values_is_per_instance_max():
    # Direct unit check of the helper C5 relies on: max is per instance, and
    # a mismatched instance set between the two arms is a loud failure, not
    # a silent intersection.
    random_values = {seed: {"IA": 1.0, "IB": 0.0} for seed in config.MODEL_SEEDS}
    cem_values = {seed: {"IA": 0.0, "IB": 1.0} for seed in config.MODEL_SEEDS}
    best_of = _best_of_instance_values(random_values, cem_values)
    assert best_of[0] == {"IA": 1.0, "IB": 1.0}

    mismatched_cem = {seed: {"IA": 0.0} for seed in config.MODEL_SEEDS}
    with pytest.raises(ValidationError, match="disagree"):
        _best_of_instance_values(random_values, mismatched_cem)


# --------------------------------------------------------------------------
# 4. Ratios exclude failures
# --------------------------------------------------------------------------


def test_ratio_excludes_failures(tmp_path):
    rows = [
        _repair_row(
            instance_id="i0", objective="l3_margin", search="gradient", checkpoint_seed="0",
            search_seed=0, fsm_hash="f0", spec_id="f0-s0", tier="t1", d_opt=1, d_found=1, success=True,
        ),
        _repair_row(
            instance_id="i1", objective="l3_margin", search="gradient", checkpoint_seed="0",
            search_seed=0, fsm_hash="f0", spec_id="f0-s0", tier="t1", d_opt=1, d_found=2, success=True,
        ),
        # A failure with d_found=3, d_opt=1 -- if it wrongly entered the
        # ratio pool at 3.0, the median of {1.0, 2.0, 3.0} would be 2.0, not
        # the correct median of {1.0, 2.0} = 1.5.
        _repair_row(
            instance_id="i2", objective="l3_margin", search="gradient", checkpoint_seed="0",
            search_seed=0, fsm_hash="f0", spec_id="f0-s0", tier="t1", d_opt=1, d_found=3, success=False,
        ),
    ]
    loaded = _load(tmp_path, rows)
    median = _median_ratio(loaded, "edit_ratio")
    assert median == pytest.approx(1.5)


# --------------------------------------------------------------------------
# 5. Ventilation: every claim carries per-tier root counts, C4/C5 also
#    per-d_opt, C6 per-horizon.
# --------------------------------------------------------------------------


def test_ventilation_present_with_root_counts(tmp_path):
    repair_rows = _make_c4_c5_rows(
        n_roots=2, gradient_fn=lambda *_: True, random_fn=lambda *_: True, cem_fn=lambda *_: False
    )
    planning_rows = _make_planning_rows(n_roots=2, gradient_fn=lambda *_: True)
    rows = _load(tmp_path, repair_rows + planning_rows)

    c4 = c4_verdict(rows)
    c5 = c5_verdict(rows)
    c6 = c6_verdict(rows)

    for tier in _TIERS:
        assert c4["per_tier"][tier]["n_contributing_fsm_hash"] == 2
        assert c5["per_tier"][tier]["gradient"]["n_contributing_fsm_hash"] == 2
        assert c5["per_tier"][tier]["best_of_random_cem"]["n_contributing_fsm_hash"] == 2
    for d in ("1", "2", "3"):
        assert c4["per_d_opt_stratum"][d]["n_contributing_fsm_hash"] == 2
        assert c5["per_d_opt_stratum"][d]["gradient"]["n_contributing_fsm_hash"] == 2
    for horizon in ("14", "22", "30"):
        assert c6["per_horizon"][horizon]["n_contributing_fsm_hash"] == 2

    # C6 has no tier axis at all (planning rows carry tier=="") -- ventilated
    # by horizon instead, and that substitution is stated, not silent.
    assert "per_tier" not in c6
    assert "tier_ventilation" in c6


# --------------------------------------------------------------------------
# 6. A stratum below 60 roots is flagged, never silently reported
# --------------------------------------------------------------------------


def test_below_root_floor_flagged_not_raised(tmp_path):
    # Fast boundary check directly on the point-estimate helper: 60 is at
    # the floor (not flagged), 59 is one below it (flagged) -- mirrors
    # docs/rock5-instance-registry-prereg.md §7.1's own (t3, d=3) = 59 case.
    macro_60 = {seed: {f"r{i}": 1.0 for i in range(60)} for seed in config.MODEL_SEEDS}
    macro_59 = {seed: {f"r{i}": 1.0 for i in range(59)} for seed in config.MODEL_SEEDS}
    assert _point_estimate_from_macro(macro_60)["below_root_floor"] is False
    assert _point_estimate_from_macro(macro_59)["below_root_floor"] is True

    # End-to-end: a 10-root registry does NOT raise (only zero roots or an
    # empty stratum does) -- it is reported, loudly flagged.
    rows = _make_c4_c5_rows(
        n_roots=10, gradient_fn=lambda *_: True, random_fn=lambda *_: True, cem_fn=lambda *_: False
    )
    loaded = _load(tmp_path, rows)
    c4 = c4_verdict(loaded)
    assert c4["headline"]["n_contributing_fsm_hash"] == 10
    assert c4["headline"]["below_root_floor"] is True
    for tier in _TIERS:
        assert c4["per_tier"][tier]["below_root_floor"] is True
    for d in ("1", "2", "3"):
        assert c4["per_d_opt_stratum"][d]["below_root_floor"] is True


# --------------------------------------------------------------------------
# 7. `_stream(4)` is used, and re-running gives identical numbers
# --------------------------------------------------------------------------


def test_rock5_uses_stream_label_4_and_is_deterministic(tmp_path):
    assert ROCK5_BOOTSTRAP_STREAM == 4

    repair_rows = _make_c4_c5_rows(
        n_roots=5, gradient_fn=lambda *_: True, random_fn=lambda *_: True, cem_fn=lambda *_: False
    )
    planning_rows = _make_planning_rows(n_roots=5, gradient_fn=lambda *_: True)
    rows = _load(tmp_path, repair_rows + planning_rows)

    assert c4_verdict(rows) == c4_verdict(rows)
    assert c5_verdict(rows) == c5_verdict(rows)
    assert c6_verdict(rows) == c6_verdict(rows)


# --------------------------------------------------------------------------
# 8. `ratio_criterion_vacuous`: false only where the arithmetic ceiling can
#    actually exceed the threshold (C4's d_opt == 1); true everywhere else.
# --------------------------------------------------------------------------


def test_ratio_criterion_vacuous_flags(tmp_path):
    repair_rows = _make_c4_c5_rows(
        n_roots=2, gradient_fn=lambda *_: True, random_fn=lambda *_: True, cem_fn=lambda *_: False
    )
    planning_rows = _make_planning_rows(n_roots=2, gradient_fn=lambda *_: True)
    rows = _load(tmp_path, repair_rows + planning_rows)

    c4 = c4_verdict(rows)
    c6 = c6_verdict(rows)

    # PROTOCOL.md §6.3 / prereg §7.3: a repair success forces d_found <= 3,
    # so the largest attainable ratio is 3.0 at d_opt=1 (CAN exceed the 2.0
    # threshold -> criterion bites -> NOT vacuous) but 1.5 at d_opt=2 and 1.0
    # at d_opt=3 (both already <= 2.0 -> can never fail -> vacuous). This is
    # the arithmetic the "bites only on d_opt == 1" rule states; it is what
    # is asserted here, not a paraphrase of it.
    assert c4["per_d_opt_stratum"]["1"]["ratio_criterion_vacuous"] is False
    assert c4["per_d_opt_stratum"]["2"]["ratio_criterion_vacuous"] is True
    assert c4["per_d_opt_stratum"]["3"]["ratio_criterion_vacuous"] is True

    # docs/rock5-instance-registry-prereg.md §7.2: C6's ratio half cannot
    # fail on this corpus at all (max attainable == threshold exactly).
    assert c6["ratio_criterion_vacuous"] is True


# --------------------------------------------------------------------------
# Bonus: the public entry point writes claims_rock5.json
# --------------------------------------------------------------------------


def test_run_rock5_claims_writes_json(tmp_path):
    repair_rows = _make_c4_c5_rows(
        n_roots=2, gradient_fn=lambda *_: True, random_fn=lambda *_: True, cem_fn=lambda *_: False
    )
    planning_rows = _make_planning_rows(n_roots=2, gradient_fn=lambda *_: True)
    _write_synthesis_csv(tmp_path / "synthesis.csv", repair_rows + planning_rows)

    result = run_rock5_claims(results_dir=tmp_path)
    assert set(result) == {"c4", "c5", "c6"}
    out_path = tmp_path / "claims_rock5.json"
    assert out_path.exists()
    import json

    on_disk = json.loads(out_path.read_text())
    assert on_disk == result


# ---------------------------------------------------------------------------
# Two checks added by the supervisor. Both pin a decision the first draft made
# differently, and both were mutation-tested: reverting the implementation
# makes them fail.
# ---------------------------------------------------------------------------


def test_the_ratio_median_is_per_instance_not_pooled_over_rows(tmp_path):
    """PROTOCOL.md §3 names "the paired **per-instance** edit ratio ... median
    <= 2.0", and per-instance is load-bearing.

    Fixture: one easy instance that succeeds on all 9 runs at ratio 1.0, and
    one hard instance that succeeds on exactly 1 of its 9 at ratio 3.0.
    - per-instance (correct): each instance contributes ONE value, so the
      values are [1.0, 3.0] and the median is 2.0.
    - row-pooled (rejected): nine 1.0s and one 3.0, so the median is 1.0.
    The rejected reading would report an instance succeeding 9/9 nine times
    against one succeeding 1/9, pulling the median toward the easy instances --
    a different statistic from the one §3 names, and a more flattering one.
    """
    rows = []
    for root_i in range(config.MIN_HELDOUT_FSMS):
        fsm_hash, spec_id = f"root{root_i:03d}", f"spec{root_i:03d}"
        for inst, d_found, n_success in (("easy", 1, 9), ("hard", 3, 1)):
            instance_id = f"{fsm_hash}-{inst}"
            k = 0
            for checkpoint_seed in config.MODEL_SEEDS:
                for search_seed in range(3):
                    ok = k < n_success
                    k += 1
                    rows.append(_repair_row(
                        instance_id=instance_id, objective="l3_margin", search="gradient",
                        checkpoint_seed=str(checkpoint_seed), search_seed=search_seed,
                        fsm_hash=fsm_hash, spec_id=spec_id, tier="t1", d_opt=1,
                        d_found=d_found, success=ok,
                    ))
    loaded = _load(tmp_path, rows)
    per_instance = _median_ratio(loaded, "edit_ratio")
    pooled = _pooled_median_ratio(loaded, "edit_ratio")
    assert pooled == pytest.approx(1.0), f"fixture is not discriminating: pooled={pooled}"
    assert per_instance == pytest.approx(2.0), (
        f"median must be over instances (expected 2.0), got {per_instance}; "
        f"the row-pooled reading would give {pooled}"
    )
    assert _n_ratio_instances(loaded) == 2 * config.MIN_HELDOUT_FSMS


def test_c6_still_applies_its_ratio_criterion_even_though_it_cannot_fail(tmp_path):
    """PROTOCOL.md §3 states C6 as a conjunction: `LB >= 0.50` **and**
    `median(len_found/len_opt) <= 1.5`. `docs/rock5-instance-registry-prereg.md`
    §7.2 measures that the second half cannot fail on this corpus -- but R1
    forbids dropping half of a frozen decision rule, even a half that cannot
    bite. Applying an unfailable criterion is free; removing it would turn a
    free safety check into a blind spot the day the ratio computation
    misbehaves.

    So: a verdict whose ratio exceeds 1.5 must come out `success = False`, and
    `ratio_criterion_vacuous` must remain a *reporting* field rather than a
    licence to skip the check.
    """
    rows = []
    for root_i in range(config.MIN_HELDOUT_FSMS):
        fsm_hash, spec_id = f"root{root_i:03d}", f"spec{root_i:03d}"
        for horizon in (14, 22, 30):
            instance_id = f"{fsm_hash}-h{horizon}"
            for checkpoint_seed in config.MODEL_SEEDS:
                for search_seed in range(3):
                    rows.append(_planning_row(
                        instance_id=instance_id, objective="l3_margin", search="gradient",
                        checkpoint_seed=str(checkpoint_seed), search_seed=search_seed,
                        fsm_hash=fsm_hash, spec_id=spec_id, horizon=horizon,
                        len_opt=2, len_found=9, success=True,   # ratio 4.5, far above 1.5
                    ))
    verdict = c6_verdict(_load(tmp_path, rows))
    assert verdict["headline"]["lower_bound"] >= 0.50, "fixture must clear the success half"
    assert verdict["success_conditions"]["ratio_meets_threshold"] is False
    assert verdict["success"] is False, (
        "C6 passed on the success rate alone -- the frozen conjunction's ratio half was dropped"
    )


def test_c4_still_applies_its_ratio_criterion_when_the_success_rate_clears(tmp_path):
    """C4's twin of the test above, and it exists because a line-targeted
    mutation showed the conjunction was unpinned on the C4 side while the C6
    side was covered: flipping `success = a and b` to `success = a` in
    `c4_verdict` left all twelve tests green.

    Fixture: every run succeeds (so the success half clears easily) at
    `d_opt = 1, d_found = 3` -- ratio 3.0, above C4's threshold of 2.0 and
    realisable, since a repair success only requires `d_found <= B_edit = 3`.
    Unlike C6's, C4's ratio half **can** genuinely fail on this corpus, and
    only on the `d_opt = 1` stratum (`docs/rock5-instance-registry-prereg.md`
    §7.3) -- which is exactly the stratum this fixture uses.
    """
    # Every d_opt stratum must be present (c4_verdict requires it, and the real
    # registry has all three), but the d=1 instances outnumber the others so the
    # headline median over instances is 3.0 -- above the 2.0 threshold. d=2 and
    # d=3 are arithmetically capped at 1.5 and 1.0, so they cannot carry it.
    cells = [(tier, 1) for tier in _TIERS] + [("t1", 2), ("t1", 3)]
    rows = []
    for root_i in range(config.MIN_HELDOUT_FSMS):
        fsm_hash, spec_id = f"root{root_i:03d}", f"spec{root_i:03d}"
        for tier, d_opt in cells:
            instance_id = f"{fsm_hash}-{tier}-d{d_opt}"
            for checkpoint_seed in config.MODEL_SEEDS:
                for search_seed in range(3):
                    rows.append(_repair_row(
                        instance_id=instance_id, objective="l3_margin", search="gradient",
                        checkpoint_seed=str(checkpoint_seed), search_seed=search_seed,
                        fsm_hash=fsm_hash, spec_id=spec_id, tier=tier, d_opt=d_opt,
                        d_found=3, success=True,
                    ))
    verdict = c4_verdict(_load(tmp_path, rows))
    assert verdict["success_conditions"]["median_edit_ratio"] == pytest.approx(3.0)
    assert verdict["headline"]["lower_bound"] >= 0.50, "fixture must clear the success half"
    assert verdict["success_conditions"]["ratio_meets_threshold"] is False
    assert verdict["success"] is False, (
        "C4 passed on the success rate alone -- the frozen conjunction's ratio half was dropped"
    )


def test_c6_reports_zero_successes_instead_of_raising(tmp_path):
    """A claims module that raises on the most negative outcome cannot report it.

    Zero successful plans is not a malformed registry -- it is a legitimate and,
    on the fit-split evidence, a likely result. PROTOCOL.md §6.3 says failures
    "are counted in the success rate, never folded into the ratio", so the ratio
    set is simply empty: the median is `None`, a criterion stated over an empty
    set is not met, and the verdict is `success = False` **with numbers**, not an
    exception.
    """
    rows = []
    for root_i in range(config.MIN_HELDOUT_FSMS):
        fsm_hash, spec_id = f"root{root_i:03d}", f"spec{root_i:03d}"
        for horizon in (14, 22, 30):
            instance_id = f"{fsm_hash}-h{horizon}"
            for checkpoint_seed in config.MODEL_SEEDS:
                for search_seed in range(3):
                    rows.append(_planning_row(
                        instance_id=instance_id, objective="l3_margin", search="gradient",
                        checkpoint_seed=str(checkpoint_seed), search_seed=search_seed,
                        fsm_hash=fsm_hash, spec_id=spec_id, horizon=horizon,
                        len_opt=4, len_found=0, success=False,
                    ))
    verdict = c6_verdict(_load(tmp_path, rows))
    assert verdict["success"] is False
    assert verdict["headline"]["point_estimate"] == pytest.approx(0.0)
    assert verdict["success_conditions"]["median_plan_length_ratio"] is None
    assert verdict["success_conditions"]["ratio_undefined_no_successes"] is True
    assert verdict["success_conditions"]["ratio_meets_threshold"] is False
    assert verdict["success_conditions"]["median_ratio_as_fraction_of_threshold"] is None

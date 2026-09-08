"""Rock 3/4 verdicts for claims C1, C1-int and C3 (`PROTOCOL.md` §3, §4.1, §4.2, §4.3).

This module turns the two frozen result registries -- `results/detection.csv`
and `results/intervention.csv` -- into the claim verdicts. It reads **only**
those CSVs plus `config.py`: never a checkpoint, never the corpus. That
independence is the point of this module living apart from whatever scored
the checkpoints -- the CSVs must contain enough to reproduce the headline
numbers on their own, and `run_claims`'s `max_abs_reproduction_gap` is the
measurement that proves it (comparing this module's from-CSV recomputation
against `detection.run_config.json`'s `point_estimates`, when that file
exists). C3 (`c3_verdict`) reads `detection.csv` only -- C3 has no
intervention-registry analogue.

**The reduction is fixed by §3, not a design choice made here**: reduced pair
-> spec -> `fsm_hash`. For one `(arm, checkpoint_seed)`: a cell is one row's
`auroc`; a spec value is the mean of its cells across tiers; a root value is
the mean of its specs; the FSM-macro average is the mean of the root values.
**The root value is the unit that enters the bootstrap.** Point estimates are
the *median* over the three checkpoint seeds of that macro average -- never
the mean -- and uncertainty is a percentile bootstrap over the held-out FSM
roots, paired across arms where §3 requires pairing: the same resampled root
indices are scored on both sides within one replicate.

**The hurdle is never moved to match an interval that grazes it.** C1's
`max(0.75, control upper bound)` and C1-int's `0.50` are copied verbatim from
§3's decision table; a result that lands just under either is reported as a
failure, not rounded up or re-described. **A negative result completes
Rock 3** (`PLAN.md`, Rock 3 "Done looks like") -- this module's job is to
report the frozen inequality's outcome, not to find a reading under which it
succeeds.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from constrained_trace_ebm.config import (
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_REPLICATIONS,
    EVAL_SEED,
    MIN_HELDOUT_FSMS,
    MODEL_SEEDS,
)
from constrained_trace_ebm.validate import ValidationError

# --------------------------------------------------------------------------
# Frozen registry schemas (PROTOCOL.md §7). Column order is part of the
# contract: a reordered header is rejected, not silently reconciled.
# --------------------------------------------------------------------------

DETECTION_COLUMNS: tuple[str, ...] = (
    "spec_id",
    "tier",
    "split",
    "regime",
    "arm",
    "checkpoint_seed",
    "fsm_hash",
    "near_cluster_id",
    "n_pairs",
    "n_pos",
    "n_neg",
    "auroc",
    "paired_ranking_accuracy",
    "mean_energy_pos",
    "mean_energy_neg",
    "checkpoint_sha256",
    "config_hash",
    "corpus_manifest_commit",
)
_DETECTION_KEY = ("spec_id", "tier", "split", "regime", "arm", "checkpoint_seed")
_DETECTION_INT_COLS = ("checkpoint_seed", "n_pairs", "n_pos", "n_neg")
_DETECTION_FLOAT_COLS = ("auroc", "paired_ranking_accuracy", "mean_energy_pos", "mean_energy_neg")

INTERVENTION_COLUMNS: tuple[str, ...] = (
    "intervention_root_id",
    "checkpoint_seed",
    "arm",
    "fsm_hash",
    "horizon",
    "spec_a_id",
    "spec_b_id",
    "energy_a_x",
    "energy_a_y",
    "energy_b_x",
    "energy_b_y",
    "rank_a_ok",
    "rank_b_ok",
    "flip",
    "checkpoint_sha256",
    "config_hash",
    "corpus_manifest_commit",
)
_INTERVENTION_KEY = ("intervention_root_id", "checkpoint_seed")
_INTERVENTION_INT_COLS = ("checkpoint_seed", "horizon")
_INTERVENTION_FLOAT_COLS = ("energy_a_x", "energy_a_y", "energy_b_x", "energy_b_y")
_INTERVENTION_BOOL_COLS = ("rank_a_ok", "rank_b_ok", "flip")

TIERS: tuple[str, ...] = ("t1", "t2", "t3")
# The arms C1 *reduces*, which is not the same as the arms C1 *compares*: the
# verdict below names `global` and `event_only` explicitly, and adding a third
# arm cannot reach it. `local_window` is here so `run_claims`' cross-check stays
# total -- it re-derives every point estimate `detection.run_config.json`
# records, and an arm scored but never reduced would be a published number
# nothing re-computes. It also gives C3 its FSM-macro reduction for free, from
# the same machinery C1 already uses rather than a second implementation of it.
_ARMS: tuple[str, ...] = ("global", "event_only", "local_window")

# PROTOCOL.md §1.1's `C1_INT_CLUSTER_COUNT` and §3's "declared exception" to
# `MIN_HELDOUT_FSMS`: C1-int bootstraps its own exact 30-root intervention
# cohort, never the 60-per-stratum floor that governs C1's two arms.
C1_INT_ROOT_COUNT = 30


# --------------------------------------------------------------------------
# Parsing helpers -- every failure raises ValidationError naming the column
# and row so a bad registry is diagnosable from the message alone.
# --------------------------------------------------------------------------


def _parse_int(value: str, *, column: str, row_index: int) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise ValidationError(f"{column}: cannot parse {value!r} as int at row {row_index}") from exc


def _parse_float_finite(value: str, *, column: str, row_index: int) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValidationError(f"{column}: cannot parse {value!r} as float at row {row_index}") from exc
    if not math.isfinite(parsed):
        raise ValidationError(f"{column}: non-finite value {value!r} at row {row_index}")
    return parsed


def _parse_bool_strict(value: str, *, column: str, row_index: int) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValidationError(f"{column}: expected 'True' or 'False' at row {row_index}, got {value!r}")


def _load_rows(
    path: Path,
    *,
    columns: tuple[str, ...],
    key_columns: tuple[str, ...],
    int_columns: tuple[str, ...],
    float_columns: tuple[str, ...],
    bool_columns: tuple[str, ...] = (),
) -> list[dict]:
    """Shared reader for both registries: exact header (set *and* order), no
    malformed rows, no duplicate or missing keys, typed and finite numeric
    columns, strictly parsed booleans."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = list(reader.fieldnames or ())
        if header != list(columns):
            raise ValidationError(f"{path}: header {header} != expected {list(columns)}")

        rows: list[dict] = []
        seen_keys: set[tuple] = set()
        for index, raw in enumerate(reader):
            # csv.DictReader puts `None` in place of any column a short row is
            # missing, and collects overflow from a long row under key `None`
            # -- either shape means the row does not have exactly `columns`.
            if None in raw or None in raw.values():
                raise ValidationError(f"{path}: row {index} has the wrong number of fields")
            row = dict(raw)
            for column in int_columns:
                row[column] = _parse_int(row[column], column=column, row_index=index)
            for column in float_columns:
                row[column] = _parse_float_finite(row[column], column=column, row_index=index)
            for column in bool_columns:
                row[column] = _parse_bool_strict(row[column], column=column, row_index=index)
            for column in key_columns:
                if row[column] == "":
                    raise ValidationError(f"{path}: row {index} missing key field {column!r}")

            key = tuple(row[column] for column in key_columns)
            if key in seen_keys:
                raise ValidationError(f"{path}: duplicate key {key}")
            seen_keys.add(key)
            rows.append(row)
    return rows


def load_detection(path: Path) -> list[dict]:
    """`results/detection.csv`, typed and schema-validated (PROTOCOL.md §7).

    Key: `spec_id x tier x split x regime x arm x checkpoint_seed`.
    """
    return _load_rows(
        path,
        columns=DETECTION_COLUMNS,
        key_columns=_DETECTION_KEY,
        int_columns=_DETECTION_INT_COLS,
        float_columns=_DETECTION_FLOAT_COLS,
    )


def load_intervention(path: Path) -> list[dict]:
    """`results/intervention.csv`, typed and schema-validated (PROTOCOL.md §7).

    Key: `intervention_root_id x checkpoint_seed`.
    """
    return _load_rows(
        path,
        columns=INTERVENTION_COLUMNS,
        key_columns=_INTERVENTION_KEY,
        int_columns=_INTERVENTION_INT_COLS,
        float_columns=_INTERVENTION_FLOAT_COLS,
        bool_columns=_INTERVENTION_BOOL_COLS,
    )


# --------------------------------------------------------------------------
# Frozen verdict wording (PROTOCOL.md §3) -- emitted verbatim, never
# paraphrased.
# --------------------------------------------------------------------------

C1_FAILURE_TEXT = (
    "C1 failed: structural generalisation failed under this frozen protocol. This is not evidence "
    "that the model memorises; no causal attribution is made without an ablation that identifies the "
    "cause."
)
C1_SUCCESS_TEXT = (
    "C1 held: the lower bound exceeded max(0.75, the event-only control's upper bound) and the point "
    "gain reached 0.10 AUROC."
)
C1_INT_FAILURE_TEXT = (
    "C1-int failed: the learned energy's within-spec ranking did not respond to the isolated Never "
    "change under this frozen protocol. No causal attribution is made without an ablation that "
    "identifies the cause."
)
C1_INT_SUCCESS_TEXT = "C1-int held: the one-sided lower bound on the double-flip rate exceeded 0.50."
# Wording copied verbatim from PROTOCOL.md §3's pre-committed sentence: "C3
# failing means *global scoring showed no advantage under this frozen
# protocol*, not 'the families were too easy'." §4.5 additionally declares C3
# descriptive by construction for this corpus -- that qualifier belongs beside
# the published numbers, not inside this string, since it is true regardless
# of which way the inequality falls.
C3_FAILURE_TEXT = (
    "C3 failed: global scoring showed no advantage under this frozen protocol. This is not evidence "
    "that the families were too easy; no causal attribution is made without an ablation that "
    "identifies the cause."
)
C3_SUCCESS_TEXT = (
    "C3 held: the one-sided lower bound on ΔAUROC (global minus local-window) on T3 reached the "
    "0.10 minimum effect."
)


# --------------------------------------------------------------------------
# The §3 reduction: cell -> spec -> fsm_hash (root). Shared by the headline
# computation and the per-tier descriptive breakdown, which is the identical
# reduction over a tier-restricted row set.
# --------------------------------------------------------------------------


def _fsm_hash_by_spec(rows: list[dict]) -> dict[str, str]:
    """§3's "three identities, one structural root": a `spec_id` must map to
    exactly one `fsm_hash`. Checked here because the reduction below silently
    assumes it."""
    mapping: dict[str, str] = {}
    for row in rows:
        spec_id, fsm_hash = row["spec_id"], row["fsm_hash"]
        if spec_id in mapping and mapping[spec_id] != fsm_hash:
            raise ValidationError(
                f"spec_id {spec_id!r} maps to two fsm_hash values: {mapping[spec_id]!r} and {fsm_hash!r}"
            )
        mapping[spec_id] = fsm_hash
    return mapping


def _fsm_macro_by_seed(
    rows: list[dict], arm: str, fsm_hash_by_spec: dict[str, str]
) -> dict[int, dict[str, float]]:
    """`{seed: {fsm_hash: root_value}}` for one arm, over whatever `rows`
    (already filtered to the relevant split/regime/tier) supplies. A spec's
    value is the mean of its cells; a root's value is the mean of its specs
    (§3). A seed entirely absent from `rows` comes back with an empty dict
    rather than a `KeyError` -- the caller's root-set-equality check
    (`_common_roots`) turns that into a clear `ValidationError` instead of a
    silent gap.
    """
    by_seed_spec: dict[int, dict[str, list[float]]] = {seed: {} for seed in MODEL_SEEDS}
    for row in rows:
        if row["arm"] != arm:
            continue
        seed = row["checkpoint_seed"]
        if seed not in by_seed_spec:
            continue  # a seed outside config.MODEL_SEEDS is not a headline seed
        by_seed_spec[seed].setdefault(row["spec_id"], []).append(row["auroc"])

    result: dict[int, dict[str, float]] = {}
    for seed in MODEL_SEEDS:
        spec_mean = {
            spec: sum(values) / len(values) for spec, values in sorted(by_seed_spec[seed].items())
        }
        root_values: dict[str, list[float]] = {}
        for spec, value in spec_mean.items():
            root_values.setdefault(fsm_hash_by_spec[spec], []).append(value)
        result[seed] = {root: sum(values) / len(values) for root, values in sorted(root_values.items())}
    return result


def _common_roots(*macro_by_seed: dict[int, dict[str, float]]) -> tuple[str, ...]:
    """The root set shared by every `(arm, seed)` reduction passed in. §3's
    pairing requires identical indexing on both sides of a paired estimand,
    and the FSM-macro average is only comparable across seeds if every seed
    saw the same roots -- so a mismatch is reported, not silently
    intersected away.
    """
    sets = [set(macro[seed]) for macro in macro_by_seed for seed in MODEL_SEEDS]
    first = sets[0]
    for other in sets[1:]:
        if other != first:
            raise ValidationError(
                f"contributing fsm_hash sets disagree across arms/seeds: symmetric difference {first ^ other}"
            )
    return tuple(sorted(first))


# --------------------------------------------------------------------------
# The bootstrap (§3): percentile over resampled FSM roots, one shared index
# draw per replicate so paired arms/estimands see the same resample.
# --------------------------------------------------------------------------


def _draw_bootstrap_indices(rng: np.random.Generator, n_roots: int, replications: int) -> np.ndarray:
    return rng.integers(0, n_roots, size=(replications, n_roots))


def _replicate_stats(
    values_by_seed: dict[int, dict[str, float]], roots: tuple[str, ...], indices: np.ndarray
) -> np.ndarray:
    """One replicate = resample roots with replacement, take each seed's mean
    over the resample, then the median across seeds (§3). Reused unchanged
    for C1 (a root's value is its AUROC macro average) and C1-int (a root's
    value is its flip indicator) -- the reduction is identical, only what a
    "root value" means differs.
    """
    seed_means = []
    for seed in MODEL_SEEDS:
        values = np.array([values_by_seed[seed][root] for root in roots])
        seed_means.append(values[indices].mean(axis=1))
    return np.median(np.stack(seed_means, axis=0), axis=0)


def _stream(label: int) -> np.random.Generator:
    """A stream deterministically derived from `config.EVAL_SEED`, distinct
    per claim so that computing C1-int never shifts C1's draws or vice versa
    -- both are pure functions of `(EVAL_SEED, label)`, not of call order or
    of whether the other claim is computed at all in the same process.
    """
    return np.random.default_rng(np.random.SeedSequence([EVAL_SEED, label]))


def _bounds(replicates: np.ndarray, alpha: float) -> tuple[float, float]:
    lower = float(np.percentile(replicates, 100 * alpha))
    upper = float(np.percentile(replicates, 100 * (1 - alpha)))
    return lower, upper


# --------------------------------------------------------------------------
# C1
# --------------------------------------------------------------------------


def _arm_summary(macro_by_seed: dict[int, dict[str, float]], roots: tuple[str, ...], indices: np.ndarray) -> dict:
    per_seed = {seed: sum(macro_by_seed[seed][root] for root in roots) / len(roots) for seed in MODEL_SEEDS}
    point = statistics.median(per_seed[seed] for seed in MODEL_SEEDS)
    replicates = _replicate_stats(macro_by_seed, roots, indices)
    lower, upper = _bounds(replicates, BOOTSTRAP_ALPHA)
    return {
        "per_seed_macro_auroc": {str(seed): value for seed, value in per_seed.items()},
        "point_estimate": point,
        "dispersion_max_minus_min": max(per_seed.values()) - min(per_seed.values()),
        "lower_bound": lower,
        "upper_bound": upper,
        "n_contributing_fsm_hash": len(roots),
    }


def _tier_breakdown(rows: list[dict], fsm_hash_by_spec: dict[str, str]) -> dict:
    """Descriptive-only per-tier point estimates: §3's reduction restricted to
    one tier at a time. Never gates C1 -- a thin or empty tier reports
    `point_estimate: None` rather than raising, because the headline
    stratum's own floor is already enforced on the ungrouped root set.
    """
    breakdown: dict[str, dict] = {}
    for tier in TIERS:
        tier_rows = [row for row in rows if row["tier"] == tier]
        entry: dict[str, dict] = {}
        for arm in _ARMS:
            macro_by_seed = _fsm_macro_by_seed(tier_rows, arm, fsm_hash_by_spec)
            per_seed_mean = {
                seed: sum(values.values()) / len(values) for seed, values in macro_by_seed.items() if values
            }
            contributing_roots = {root for values in macro_by_seed.values() for root in values}
            entry[arm] = {
                "point_estimate": statistics.median(per_seed_mean.values()) if per_seed_mean else None,
                "n_contributing_fsm_hash": len(contributing_roots),
            }
        breakdown[tier] = entry
    return breakdown


def c1_verdict(rows: list[dict]) -> dict:
    """PROTOCOL.md §3's C1 decision: FSM-macro AUROC on the
    structurally-unseen split, matched regime, global arm versus the
    event-only control (§4.2).

    `rows` is `load_detection`'s output (or an equivalent list of typed
    dicts).
    """
    total = len(rows)
    after_split = [row for row in rows if row["split"] == "test_structural"]
    dropped_by_split = total - len(after_split)
    after_regime = [row for row in after_split if row["regime"] == "matched"]
    dropped_by_regime = len(after_split) - len(after_regime)
    if not after_regime:
        raise ValidationError(
            "c1_verdict: the split=='test_structural' and regime=='matched' filter (PROTOCOL.md §3) "
            f"left zero rows out of {total} total ({dropped_by_split} dropped by split, "
            f"{dropped_by_regime} by regime)"
        )

    fsm_hash_by_spec = _fsm_hash_by_spec(after_regime)
    macro_by_arm_seed = {arm: _fsm_macro_by_seed(after_regime, arm, fsm_hash_by_spec) for arm in _ARMS}
    roots = _common_roots(*macro_by_arm_seed.values())
    if len(roots) < MIN_HELDOUT_FSMS:
        raise ValidationError(
            f"c1_verdict: only {len(roots)} contributing fsm_hash roots, below "
            f"config.MIN_HELDOUT_FSMS={MIN_HELDOUT_FSMS} (PROTOCOL.md §3)"
        )

    indices = _draw_bootstrap_indices(_stream(0), len(roots), BOOTSTRAP_REPLICATIONS)
    arms = {arm: _arm_summary(macro_by_arm_seed[arm], roots, indices) for arm in _ARMS}

    hurdle = max(0.75, arms["event_only"]["upper_bound"])
    lower_bound_exceeds_hurdle = arms["global"]["lower_bound"] > hurdle
    point_gain = arms["global"]["point_estimate"] - arms["event_only"]["point_estimate"]
    point_gain_meets_minimum = point_gain >= 0.10
    success = lower_bound_exceeds_hurdle and point_gain_meets_minimum

    return {
        "claim": "C1",
        "success": success,
        "verdict_text": C1_SUCCESS_TEXT if success else C1_FAILURE_TEXT,
        "filter": {
            "rows_total": total,
            "dropped_by_split_filter": dropped_by_split,
            "dropped_by_regime_filter": dropped_by_regime,
            "rows_used": len(after_regime),
        },
        "arms": arms,
        "point_gain_global_minus_event_only": point_gain,
        "success_conditions": {
            "lower_bound_exceeds_hurdle": lower_bound_exceeds_hurdle,
            "hurdle": hurdle,
            "point_gain_meets_minimum": point_gain_meets_minimum,
            "minimum_point_gain": 0.10,
        },
        "per_tier": _tier_breakdown(after_regime, fsm_hash_by_spec),
        "bootstrap": {"replications": BOOTSTRAP_REPLICATIONS, "alpha": BOOTSTRAP_ALPHA},
    }


# --------------------------------------------------------------------------
# C1-int
# --------------------------------------------------------------------------


def _flip_values_by_seed(rows: list[dict]) -> dict[int, dict[str, float]]:
    by_seed: dict[int, dict[str, float]] = {seed: {} for seed in MODEL_SEEDS}
    for row in rows:
        if row["arm"] != "global":
            raise ValidationError(
                f"c1_int_verdict: intervention.csv row for root {row['intervention_root_id']!r} has "
                f"arm={row['arm']!r}; PROTOCOL.md §7/§4.1 declare this registry arm=='global' only"
            )
        seed = row["checkpoint_seed"]
        if seed not in by_seed:
            continue  # a seed outside config.MODEL_SEEDS is not a headline seed
        by_seed[seed][row["intervention_root_id"]] = 1.0 if row["flip"] else 0.0
    return by_seed


def c1_int_verdict(rows: list[dict]) -> dict:
    """PROTOCOL.md §3/§4.1's C1-int decision: the double-flip rate on the
    frozen 30-root intervention cohort.

    `rows` is `load_intervention`'s output (or an equivalent list of typed
    dicts).
    """
    by_seed = _flip_values_by_seed(rows)
    roots = _common_roots(by_seed)
    if len(roots) != C1_INT_ROOT_COUNT:
        raise ValidationError(
            f"c1_int_verdict: {len(roots)} contributing fsm_hash roots, expected exactly "
            f"C1_INT_ROOT_COUNT={C1_INT_ROOT_COUNT} (PROTOCOL.md §1.1/§3's declared exception to "
            "MIN_HELDOUT_FSMS)"
        )

    per_seed = {seed: sum(by_seed[seed][root] for root in roots) / len(roots) for seed in MODEL_SEEDS}
    point = statistics.median(per_seed[seed] for seed in MODEL_SEEDS)

    indices = _draw_bootstrap_indices(_stream(1), len(roots), BOOTSTRAP_REPLICATIONS)
    replicates = _replicate_stats(by_seed, roots, indices)
    lower, upper = _bounds(replicates, BOOTSTRAP_ALPHA)

    success = lower > 0.50
    return {
        "claim": "C1-int",
        "success": success,
        "verdict_text": C1_INT_SUCCESS_TEXT if success else C1_INT_FAILURE_TEXT,
        "per_seed_flip_rate": {str(seed): value for seed, value in per_seed.items()},
        "point_estimate": point,
        "dispersion_max_minus_min": max(per_seed.values()) - min(per_seed.values()),
        "lower_bound": lower,
        "upper_bound": upper,
        "n_contributing_fsm_hash": len(roots),
        "hurdle": 0.50,
        # The random null is 0.25 (two independent within-spec rankings each
        # flipping by chance): two independent inequalities, not "chance"
        # itself -- §3 deliberately sets the hurdle at 0.50, not 0.25.
        "random_null": 0.25,
        "bootstrap": {"replications": BOOTSTRAP_REPLICATIONS, "alpha": BOOTSTRAP_ALPHA},
    }


# --------------------------------------------------------------------------
# C3
# --------------------------------------------------------------------------

# PROTOCOL.md §3's C3 row names exactly these two arms; `event_only` is C1's
# control and plays no part here. Kept separate from `_ARMS` (which lists the
# three arms C1 *reduces*, not the two C3 *compares* -- see `_ARMS`'s own
# comment) so a reader does not have to infer C3's arm pair from C1's.
_C3_ARMS: tuple[str, ...] = ("global", "local_window")


def c3_verdict(rows: list[dict]) -> dict:
    """PROTOCOL.md §3's C3 decision: paired ΔAUROC (global minus local-window)
    on T3, structurally-unseen split, matched regime (§4.7: satisfied by
    construction on this corpus -- every row already carries regime=='matched'
    -- so the filter below drops nothing today but stays in place rather than
    being assumed).

    Reuses C1's reduction and bootstrap machinery wholesale
    (`_fsm_hash_by_spec`, `_fsm_macro_by_seed`, `_common_roots`,
    `_draw_bootstrap_indices`, `_replicate_stats`, `_arm_summary`,
    `_tier_breakdown`) rather than a second implementation of it -- exactly
    what `_ARMS`'s own comment promises ("gives C3 its FSM-macro reduction for
    free"). The one genuinely new step is the *paired difference*: C1 never
    needs it (it checks `global`'s own lower bound against a hurdle derived
    from `event_only`'s own upper bound -- two separate intervals, never
    subtracted), but §3 requires "the same sampled FSM indices... on both
    sides" for a paired estimand, so the `global`/`local_window` replicate
    arrays -- built from one shared `indices` draw over the T3-only root set
    -- are subtracted elementwise before taking percentiles. That shared draw
    is `_draw_bootstrap_indices` called once and handed to both arms, the same
    pattern `c1_verdict` already uses to keep its own arms comparable.

    `rows` is `load_detection`'s output (or an equivalent list of typed
    dicts).
    """
    total = len(rows)
    after_split = [row for row in rows if row["split"] == "test_structural"]
    dropped_by_split = total - len(after_split)
    after_regime = [row for row in after_split if row["regime"] == "matched"]
    dropped_by_regime = len(after_split) - len(after_regime)
    after_tier = [row for row in after_regime if row["tier"] == "t3"]
    dropped_by_tier = len(after_regime) - len(after_tier)
    if not after_tier:
        raise ValidationError(
            "c3_verdict: the split=='test_structural', regime=='matched', tier=='t3' filter "
            f"(PROTOCOL.md §3/§4.3) left zero rows out of {total} total ({dropped_by_split} dropped "
            f"by split, {dropped_by_regime} by regime, {dropped_by_tier} by tier)"
        )

    # `_fsm_hash_by_spec` is built from every tier (`after_regime`), not just
    # T3, because `_tier_breakdown` below needs the full spec->root map to
    # describe T1/T2 too; the headline reduction itself only ever looks up
    # specs actually present in `after_tier`.
    fsm_hash_by_spec = _fsm_hash_by_spec(after_regime)
    macro_by_arm_seed = {arm: _fsm_macro_by_seed(after_tier, arm, fsm_hash_by_spec) for arm in _C3_ARMS}
    roots = _common_roots(*macro_by_arm_seed.values())
    if len(roots) < MIN_HELDOUT_FSMS:
        raise ValidationError(
            f"c3_verdict: only {len(roots)} contributing fsm_hash roots on T3, below "
            f"config.MIN_HELDOUT_FSMS={MIN_HELDOUT_FSMS} (PROTOCOL.md §3)"
        )

    indices = _draw_bootstrap_indices(_stream(2), len(roots), BOOTSTRAP_REPLICATIONS)
    arms = {arm: _arm_summary(macro_by_arm_seed[arm], roots, indices) for arm in _C3_ARMS}

    # The paired difference itself: `indices` was drawn once above and fed to
    # both arms, so replicate i on each side resampled the identical roots --
    # subtracting elementwise is what makes this a paired bootstrap of the
    # *difference* rather than two separately-bootstrapped intervals compared
    # after the fact.
    global_replicates = _replicate_stats(macro_by_arm_seed["global"], roots, indices)
    local_replicates = _replicate_stats(macro_by_arm_seed["local_window"], roots, indices)
    delta_replicates = global_replicates - local_replicates
    delta_lower, delta_upper = _bounds(delta_replicates, BOOTSTRAP_ALPHA)

    point_delta = arms["global"]["point_estimate"] - arms["local_window"]["point_estimate"]
    lower_bound_meets_minimum = delta_lower >= 0.10
    success = lower_bound_meets_minimum

    # Descriptive ventilation, T1/T2/T3: the same tier x arm reduction C1
    # already computes (`_tier_breakdown`, run once over every tier, never
    # gated by MIN_HELDOUT_FSMS -- only the T3 headline above is), reshaped to
    # the three quantities PROTOCOL.md's measurement rule asks every
    # aggregate to travel with: global, local-window, and their delta.
    tier_breakdown = _tier_breakdown(after_regime, fsm_hash_by_spec)
    per_tier = {}
    for tier, entry in tier_breakdown.items():
        g = entry["global"]["point_estimate"]
        loc = entry["local_window"]["point_estimate"]
        per_tier[tier] = {
            "global": g,
            "local_window": loc,
            "delta": (g - loc) if (g is not None and loc is not None) else None,
            "n_contributing_fsm_hash": {
                "global": entry["global"]["n_contributing_fsm_hash"],
                "local_window": entry["local_window"]["n_contributing_fsm_hash"],
            },
        }

    return {
        "claim": "C3",
        "success": success,
        "verdict_text": C3_SUCCESS_TEXT if success else C3_FAILURE_TEXT,
        "filter": {
            "rows_total": total,
            "dropped_by_split_filter": dropped_by_split,
            "dropped_by_regime_filter": dropped_by_regime,
            "dropped_by_tier_filter": dropped_by_tier,
            "rows_used": len(after_tier),
        },
        "arms": arms,
        "delta_global_minus_local_window": {
            "point_estimate": point_delta,
            "lower_bound": delta_lower,
            "upper_bound": delta_upper,
        },
        "success_conditions": {
            "lower_bound_meets_minimum": lower_bound_meets_minimum,
            "minimum_lower_bound": 0.10,
        },
        "per_tier": per_tier,
        "n_contributing_fsm_hash": len(roots),
        "bootstrap": {"replications": BOOTSTRAP_REPLICATIONS, "alpha": BOOTSTRAP_ALPHA},
    }


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


def run_claims(results_dir: Path = Path("results")) -> dict:
    """Load both frozen registries, compute both verdicts, write and return
    `results/claims_rock3.json` (sorted keys, indent 2, trailing newline).

    If `results_dir/detection.run_config.json` exists, its `point_estimates`
    field (`{arm: {seed: fsm_macro_auroc}}`, seeds as string keys) is compared
    against this module's own from-CSV recomputation of the same per-seed
    macro averages; `max_abs_reproduction_gap` is the largest absolute
    difference found. That number is a gate cell: it is the demonstration
    that `detection.csv` alone is sufficient to reproduce the headline.
    """
    detection_rows = load_detection(results_dir / "detection.csv")
    intervention_rows = load_intervention(results_dir / "intervention.csv")

    c1 = c1_verdict(detection_rows)
    c1_int = c1_int_verdict(intervention_rows)
    c3 = c3_verdict(detection_rows)

    run_config_path = results_dir / "detection.run_config.json"
    if run_config_path.exists():
        recorded = json.loads(run_config_path.read_text()).get("point_estimates", {})
        gaps: list[float] = []
        for arm, seed_map in recorded.items():
            if arm not in c1["arms"]:
                raise ValidationError(f"run_claims: {run_config_path} names unknown arm {arm!r}")
            per_seed = c1["arms"][arm]["per_seed_macro_auroc"]
            for seed_key, recorded_value in seed_map.items():
                if seed_key not in per_seed:
                    raise ValidationError(
                        f"run_claims: {run_config_path} names seed {seed_key!r} for arm {arm!r}, "
                        "absent from the recomputed detection.csv reduction"
                    )
                gaps.append(abs(float(recorded_value) - per_seed[seed_key]))
        reproduction_check = {
            "max_abs_reproduction_gap": max(gaps) if gaps else None,
            "source": str(run_config_path),
        }
    else:
        reproduction_check = {
            "max_abs_reproduction_gap": None,
            "source": None,
            "note": f"{run_config_path} not found; the CSV-only reproduction gap was not computed",
        }

    result = {"c1": c1, "c1_int": c1_int, "c3": c3, "reproduction_check": reproduction_check}

    out_path = results_dir / "claims_rock3.json"
    out_path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


C2_SUCCESS_TEXT = (
    "C2 held: the localisation lower bound exceeded the position-only baseline's upper bound and the "
    "absolute effect reached 0.15."
)
C2_FAILURE_TEXT = (
    "C2 failed: witness localisation did not beat the declared tier-and-horizon positional prior by the "
    "pre-registered margin under this frozen protocol. This is not evidence that the energy carries no "
    "positional information; no causal attribution is made without an ablation that identifies the cause."
)

_C2_ARMS: tuple[str, ...] = ("global", "position_only")
_C2_MIN_EFFECT = 0.15


def _c2_macro_by_seed(rows: list[dict], arm: str, metric: str) -> dict[int, dict[str, float]]:
    """§3's reduction applied to the localisation registry: instance -> spec ->
    `fsm_hash`, one value per (seed, root). Identical in shape to
    `_fsm_macro_by_seed`, but reading a per-instance boolean rather than a
    per-cell AUROC -- localisation has no cell-level statistic to average."""
    by_seed_spec: dict[int, dict[str, list[float]]] = {seed: {} for seed in MODEL_SEEDS}
    fsm_of_spec: dict[str, str] = {}
    for row in rows:
        if row["arm"] != arm:
            continue
        seed = int(row["checkpoint_seed"])
        if seed not in by_seed_spec:
            continue
        fsm_of_spec[row["spec_id"]] = row["fsm_hash"]
        by_seed_spec[seed].setdefault(row["spec_id"], []).append(1.0 if row[metric] == "True" else 0.0)

    out: dict[int, dict[str, float]] = {}
    for seed, by_spec in by_seed_spec.items():
        by_root: dict[str, list[float]] = {}
        for spec_id, values in by_spec.items():
            by_root.setdefault(fsm_of_spec[spec_id], []).append(sum(values) / len(values))
        out[seed] = {root: sum(v) / len(v) for root, v in by_root.items()}
    return out


def c2_verdict(localisation_rows: list[dict], metric: str = "within_pm1") -> dict:
    """PROTOCOL.md §3's C2 row: top-1 witness localisation within +/-1 step on
    single-violation T2/T3, against the executable position-only baseline.

    Success is BOTH inequalities, never one: the bootstrap lower bound of the
    `global` arm must exceed the baseline's UPPER bound -- two separate
    intervals, not an overlap test -- **and** the absolute effect must reach
    0.15. A run that clears one and misses the other is a failure, reported as
    one; §3's "thresholds are deliberately modest" is a reason not to move
    them, not a reason to read them loosely.

    The registry has already restricted the population to single-violation
    T2/T3 with the ground truth taken from `Verdict.violation_index`
    (PROTOCOL.md §4.4); this function re-derives nothing about eligibility and
    would be measuring something else if it did.
    """
    macro_by_arm_seed = {arm: _c2_macro_by_seed(localisation_rows, arm, metric) for arm in _C2_ARMS}
    roots = _common_roots(*macro_by_arm_seed.values())
    if len(roots) < MIN_HELDOUT_FSMS:
        raise ValidationError(
            f"c2_verdict: only {len(roots)} contributing fsm_hash roots, below "
            f"config.MIN_HELDOUT_FSMS={MIN_HELDOUT_FSMS} (PROTOCOL.md §3)"
        )

    indices = _draw_bootstrap_indices(_stream(3), len(roots), BOOTSTRAP_REPLICATIONS)
    arms = {arm: _arm_summary(macro_by_arm_seed[arm], roots, indices) for arm in _C2_ARMS}

    effect = arms["global"]["point_estimate"] - arms["position_only"]["point_estimate"]
    beats_baseline = arms["global"]["lower_bound"] > arms["position_only"]["upper_bound"]
    effect_meets_minimum = effect >= _C2_MIN_EFFECT
    success = beats_baseline and effect_meets_minimum

    per_tier: dict[str, dict] = {}
    for tier in ("t2", "t3"):
        subset = [r for r in localisation_rows if r["tier"] == tier]
        if not subset:
            continue
        per_tier[tier] = {}
        for arm in _C2_ARMS:
            macro = _c2_macro_by_seed(subset, arm, metric)
            common = _common_roots(macro)
            per_tier[tier][arm] = {
                "point_estimate": statistics.median(
                    sum(macro[s][r] for r in common) / len(common) for s in MODEL_SEEDS
                ),
                "n_contributing_fsm_hash": len(common),
            }
        per_tier[tier]["effect"] = (
            per_tier[tier]["global"]["point_estimate"] - per_tier[tier]["position_only"]["point_estimate"]
        )

    return {
        "claim": "C2",
        "metric": metric,
        "success": success,
        "verdict_text": C2_SUCCESS_TEXT if success else C2_FAILURE_TEXT,
        "arms": arms,
        "effect_global_minus_position_only": effect,
        "success_conditions": {
            "lower_bound_exceeds_baseline_upper_bound": beats_baseline,
            "baseline_upper_bound": arms["position_only"]["upper_bound"],
            "effect_meets_minimum": effect_meets_minimum,
            "minimum_effect": _C2_MIN_EFFECT,
        },
        "per_tier": per_tier,
        "n_contributing_fsm_hash": len(roots),
        "bootstrap": {"replications": BOOTSTRAP_REPLICATIONS, "alpha": BOOTSTRAP_ALPHA},
    }


# --------------------------------------------------------------------------
# C4/C5/C6 (Rock 5) -- PROTOCOL.md §3's decision table rows and §6's repair/
# planning procedures, computed from `results/synthesis.csv` alone.
#
# Rock 5's registry has one more reduction layer than detection/localisation:
# a row is one `search_seed` replicate of one instance, so the §3 reduction
# here is instance -> spec -> fsm_hash, where instance = mean over
# `search_seed` (§6.2 "Seed aggregation"). Everything below the instance
# layer -- `_common_roots`, `_draw_bootstrap_indices`, `_replicate_stats`,
# `_arm_summary`, `_bounds`, `_stream` -- is the exact C1/C2/C3 machinery,
# reused unchanged; only the extra instance-level reduction and the
# edit/length-ratio quality criteria are new.
#
# `ROCK5_BOOTSTRAP_STREAM = 4`: labels 0-3 are C1/C1-int/C3/C2
# (docs/rock5-instance-registry-prereg.md §5.1); every bootstrap draw in this
# section uses this one label, called fresh at each site that needs it --
# `_stream` builds an independent generator from `(EVAL_SEED, label)` on
# every call, so this is deterministic and reproducible without the sites
# stepping on each other's draws.
# --------------------------------------------------------------------------

ROCK5_BOOTSTRAP_STREAM = 4
DEFAULT_RESULTS_DIR = Path("results")

_ROCK5_SYNTHESIS_KEY: tuple[str, ...] = (
    "task", "instance_id", "objective", "search", "checkpoint_seed", "search_seed",
)

TASKS: tuple[str, ...] = ("repair", "planning")


def load_synthesis(path: Path) -> list[dict]:
    """`results/synthesis.csv`, schema- and key-validated against
    `synthesis.SYNTHESIS_COLUMNS` (imported lazily so importing `claims`
    itself stays torch-free for callers that only need C1/C2/C3 -- this
    module's own docstring's "never a checkpoint" promise extends to import
    cost, not just to what gets read).

    Key: `task x instance_id x objective x search x checkpoint_seed x
    search_seed`. Only `search_seed` (always numeric) and `success` (always
    "True"/"False") are typed by `_load_rows` here: every other numeric
    column is task-conditionally empty (docs/rock5-registry-sizing.md §3 --
    `d_opt`/`edit_ratio` on planning rows, `len_opt`/`plan_length_ratio` on
    repair rows, `d_opt_stratum` on planning rows), so `_load_rows`'s
    blanket int/float parsing -- which raises on `""` -- cannot be pointed at
    them. The Rock 5 reduction helpers below coerce those columns themselves,
    once they know which task's rows they are looking at.
    """
    from constrained_trace_ebm.synthesis import SYNTHESIS_COLUMNS

    return _load_rows(
        path,
        columns=SYNTHESIS_COLUMNS,
        key_columns=_ROCK5_SYNTHESIS_KEY,
        int_columns=("search_seed",),
        float_columns=(),
        bool_columns=("success",),
    )


def _spec_by_instance(rows: list[dict]) -> dict[str, str]:
    """Rock 5's registry adds an `instance_id -> spec_id` layer beneath
    `_fsm_hash_by_spec`'s `spec_id -> fsm_hash` -- checked the same way and
    for the same reason: the reduction below silently assumes this map is a
    function."""
    mapping: dict[str, str] = {}
    for row in rows:
        instance_id, spec_id = row["instance_id"], row["spec_id"]
        if instance_id in mapping and mapping[instance_id] != spec_id:
            raise ValidationError(
                f"instance_id {instance_id!r} maps to two spec_id values: "
                f"{mapping[instance_id]!r} and {spec_id!r}"
            )
        mapping[instance_id] = spec_id
    return mapping


def _rows_by_d_opt_stratum(rows: list[dict]) -> dict[int, list[dict]]:
    """PROTOCOL.md §6.3 / docs/rock5-instance-registry-prereg.md §2's three
    repair strata: buckets rows by the registry's own `d_opt_stratum` column
    (equal to `d_opt` for every repair row -- `synthesis._repair_row` sets
    both from the same `instance.d_opt`), so the split matches the frozen
    registry rather than recomputing it. Rows with `d_opt_stratum == ""`
    (every planning row) are simply not repair rows and are dropped here."""
    buckets: dict[int, list[dict]] = {1: [], 2: [], 3: []}
    for row in rows:
        stratum = row["d_opt_stratum"]
        if stratum != "":
            buckets[int(stratum)].append(row)
    return buckets


def _rock5_instance_values(rows: list[dict]) -> dict[int, dict[str, float]]:
    """§6.2's "Seed aggregation": the instance-level outcome is the mean
    `success` over a cell's `search_seed` replicates. `rows` is assumed
    already filtered to one `(task, objective, search)` cell (and optionally
    one tier/`d_opt`/horizon stratum of it). Keyed by int `checkpoint_seed`
    (0/1/2, `"none"` rows dropped) so the result feeds `_common_roots` /
    `_replicate_stats` / `_arm_summary` unchanged -- those iterate
    `config.MODEL_SEEDS`, which are ints, exactly as `_fsm_macro_by_seed`
    pre-populates every seed key so a seed absent from `rows` comes back as
    an empty dict rather than a `KeyError` later.
    """
    grouped: dict[int, dict[str, list[float]]] = {seed: {} for seed in MODEL_SEEDS}
    for row in rows:
        if row["checkpoint_seed"] == "none":
            continue
        seed = int(row["checkpoint_seed"])
        if seed not in grouped:
            continue  # a seed outside config.MODEL_SEEDS is not a headline seed
        grouped[seed].setdefault(row["instance_id"], []).append(1.0 if row["success"] else 0.0)
    return {
        seed: {instance: sum(values) / len(values) for instance, values in sorted(by_instance.items())}
        for seed, by_instance in grouped.items()
    }


def _rock5_macro_by_seed(
    instance_values_by_seed: dict[int, dict[str, float]],
    spec_by_instance: dict[str, str],
    fsm_hash_by_spec: dict[str, str],
) -> dict[int, dict[str, float]]:
    """§3's reduction, one level deeper than `_fsm_macro_by_seed`: instance ->
    spec -> `fsm_hash`, given per-instance values already reduced over
    `search_seed` (`_rock5_instance_values`, or `_best_of_instance_values`
    for C5's comparator). Reused for every Rock 5 estimand -- gradient's,
    random's and CEM's own success rates, and the best-of-{random, CEM}
    values -- so the hierarchy is identical for all of them; only the
    per-instance input differs.
    """
    result: dict[int, dict[str, float]] = {}
    for seed in MODEL_SEEDS:
        by_spec: dict[str, list[float]] = {}
        for instance_id, value in instance_values_by_seed[seed].items():
            by_spec.setdefault(spec_by_instance[instance_id], []).append(value)
        spec_mean = {spec: sum(v) / len(v) for spec, v in sorted(by_spec.items())}
        by_root: dict[str, list[float]] = {}
        for spec, value in spec_mean.items():
            by_root.setdefault(fsm_hash_by_spec[spec], []).append(value)
        result[seed] = {root: sum(v) / len(v) for root, v in sorted(by_root.items())}
    return result


def _best_of_instance_values(
    random_values: dict[int, dict[str, float]], cem_values: dict[int, dict[str, float]]
) -> dict[int, dict[str, float]]:
    """C5's comparator (PROTOCOL.md §6.2's "Best of {random, CEM}" bullet):
    `max(mean_success_random, mean_success_cem)` taken PER INSTANCE, before
    any instance -> spec -> root averaging runs. Taking the max here rather
    than after each arm is already reduced to its own root/spec scalar is
    the entire point -- for any instance, `max(a, b) >= a` and `>= b`, so
    averaging the per-instance max is never smaller than the max of two
    already-averaged arms (Jensen); reducing first and maxing two scalars
    would understate the comparator's true best-of strength and inflate C5's
    delta. This is exactly the "before the bootstrap inflates confidence"
    failure the spec warns about, generalised: the same inequality holds
    whether the premature reduction is over roots or over instances.

    Because this per-instance value depends only on the full, non-resampled
    row set, it is numerically identical whether it is computed once (here)
    or freshly inside every one of the 10 000 bootstrap replicates --
    `_rock5_macro_by_seed` and `_replicate_stats` apply the ordinary
    root-resampling on top of it exactly as they do for gradient's own
    values, so the max genuinely is evaluated "inside" every resample, just
    without redundantly recomputing an invariant number 10 000 times.

    Raises rather than silently unioning if random and CEM ever cover
    different instance sets at some seed -- `_common_roots`'s own "a mismatch
    is reported, not silently intersected away" convention.
    """
    result: dict[int, dict[str, float]] = {}
    for seed in MODEL_SEEDS:
        random_instances = set(random_values[seed])
        cem_instances = set(cem_values[seed])
        if random_instances != cem_instances:
            raise ValidationError(
                f"c5_verdict: random and CEM instance sets disagree at checkpoint_seed={seed}: "
                f"symmetric difference {random_instances ^ cem_instances}"
            )
        result[seed] = {
            instance: max(random_values[seed][instance], cem_values[seed][instance])
            for instance in random_instances
        }
    return result


def _point_estimate_from_macro(macro_by_seed: dict[int, dict[str, float]]) -> dict | None:
    """Descriptive-only summary from an already root-reduced macro dict:
    point estimate (median over whichever checkpoints have data), per-
    checkpoint values, dispersion, and root count -- no bootstrap. Mirrors
    `_tier_breakdown`'s lenient convention (union of contributing roots
    across seeds, median over whichever seeds are non-empty) rather than
    `_common_roots`'s strict equality check: a descriptive stratum need not
    have every checkpoint represented, unlike a headline estimand. `None` if
    every seed is empty.
    """
    per_seed_mean = {
        seed: sum(values.values()) / len(values) for seed, values in macro_by_seed.items() if values
    }
    if not per_seed_mean:
        return None
    contributing_roots = {root for values in macro_by_seed.values() for root in values}
    return {
        "point_estimate": statistics.median(per_seed_mean.values()),
        "per_checkpoint_success_rate": {str(seed): value for seed, value in per_seed_mean.items()},
        "checkpoint_dispersion_max_minus_min": max(per_seed_mean.values()) - min(per_seed_mean.values()),
        "n_contributing_fsm_hash": len(contributing_roots),
        "below_root_floor": len(contributing_roots) < MIN_HELDOUT_FSMS,
    }


def _rock5_point_estimate(
    rows: list[dict], spec_by_instance: dict[str, str], fsm_hash_by_spec: dict[str, str]
) -> dict | None:
    """`_point_estimate_from_macro` starting from raw rows of one cell/
    stratum. `None` if `rows` is empty or produces zero contributing roots --
    callers decide whether that is a hard failure (a stratum the frozen
    registry promises is non-empty) or a reportable gap."""
    if not rows:
        return None
    macro_by_seed = _rock5_macro_by_seed(_rock5_instance_values(rows), spec_by_instance, fsm_hash_by_spec)
    return _point_estimate_from_macro(macro_by_seed)


def _bootstrap_estimate_from_macro(macro_by_seed: dict[int, dict[str, float]], *, stream_label: int) -> dict | None:
    """The headline (gating) counterpart of `_point_estimate_from_macro`:
    same reduction, plus the percentile bootstrap over FSM roots (§3),
    reusing `_common_roots` (strict -- a headline estimand needs every
    checkpoint to have seen the same roots), `_draw_bootstrap_indices`,
    `_arm_summary` and `_stream` wholesale. `None` if there are zero
    contributing roots."""
    roots = _common_roots(macro_by_seed)
    if not roots:
        return None
    indices = _draw_bootstrap_indices(_stream(stream_label), len(roots), BOOTSTRAP_REPLICATIONS)
    summary = _arm_summary(macro_by_seed, roots, indices)
    return {
        "point_estimate": summary["point_estimate"],
        "per_checkpoint_success_rate": summary["per_seed_macro_auroc"],
        "checkpoint_dispersion_max_minus_min": summary["dispersion_max_minus_min"],
        "lower_bound": summary["lower_bound"],
        "upper_bound": summary["upper_bound"],
        "n_contributing_fsm_hash": summary["n_contributing_fsm_hash"],
        "below_root_floor": summary["n_contributing_fsm_hash"] < MIN_HELDOUT_FSMS,
    }


def _rock5_bootstrap_estimate(
    rows: list[dict], spec_by_instance: dict[str, str], fsm_hash_by_spec: dict[str, str], *, stream_label: int
) -> dict | None:
    """`_bootstrap_estimate_from_macro` starting from raw rows of one cell."""
    if not rows:
        return None
    macro_by_seed = _rock5_macro_by_seed(_rock5_instance_values(rows), spec_by_instance, fsm_hash_by_spec)
    return _bootstrap_estimate_from_macro(macro_by_seed, stream_label=stream_label)


def _median_ratio(rows: list[dict], ratio_column: str) -> float | None:
    """PROTOCOL.md §3: "the paired **per-instance** edit ratio `d_found /
    d_opt` has median <= 2.0" (and §6.3 the same for `len_found / len_opt`).

    **Per-instance is load-bearing, and this is the reduction it names.** Each
    instance contributes exactly ONE value -- the mean of its own successful
    runs' ratios, matching §6.2's "the instance-level outcome is the mean over
    search seeds" -- and the median is taken over instances. Pooling the raw
    (checkpoint, search_seed, instance) rows instead would weight an instance
    by *how many* of its nine runs happened to succeed, so an instance
    succeeding 9/9 would count nine times against one succeeding 1/9, pulling
    the median toward the easy instances. That is a different statistic from
    the one §3 names.

    `success == False` rows never contribute (§6.3: "failures ... never enter
    the ratio"); they are already counted in the success rate. `None` when no
    instance has a successful run.

    §3 attaches no bootstrap to this statistic -- unlike the success-rate
    estimand it is a bare "median <= threshold" -- so none is invented here.
    `_pooled_median_ratio` reports the row-pooled figure beside it so a reader
    can see whether the reduction moved the number.
    """
    per_instance: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["success"]:
            per_instance[row["instance_id"]].append(float(row[ratio_column]))
    values = [statistics.fmean(v) for v in per_instance.values()]
    return statistics.median(values) if values else None


def _pooled_median_ratio(rows: list[dict], ratio_column: str) -> float | None:
    """The row-pooled median `_median_ratio` deliberately does not use, kept
    and reported so the interpretive call above is visible rather than buried:
    if the two agree, the choice did not matter; if they differ, the reader
    sees by how much."""
    values = [float(row[ratio_column]) for row in rows if row["success"]]
    return statistics.median(values) if values else None


def _n_ratio_instances(rows: list[dict]) -> int:
    """How many distinct instances contribute to `_median_ratio` -- the n a
    median over instances is actually taken over."""
    return len({row["instance_id"] for row in rows if row["success"]})


def _c5_paired_point_estimate(
    gradient_rows: list[dict],
    random_rows: list[dict],
    cem_rows: list[dict],
    spec_by_instance: dict[str, str],
    fsm_hash_by_spec: dict[str, str],
) -> dict | None:
    """Descriptive (non-bootstrapped) per-stratum ventilation for C5: both
    sides of the paired comparison, reduced identically to the headline --
    the best-of value is still taken per instance before any averaging (see
    `_best_of_instance_values`) -- but with point estimates only, mirroring
    `_rock5_point_estimate`'s convention that a stratum's own uncertainty is
    not part of the decision rule. `None` if any of the three searches has
    no rows, or the reduction leaves either side with zero roots.
    """
    if not gradient_rows or not random_rows or not cem_rows:
        return None
    gradient_macro = _rock5_macro_by_seed(
        _rock5_instance_values(gradient_rows), spec_by_instance, fsm_hash_by_spec
    )
    best_of_values = _best_of_instance_values(
        _rock5_instance_values(random_rows), _rock5_instance_values(cem_rows)
    )
    best_of_macro = _rock5_macro_by_seed(best_of_values, spec_by_instance, fsm_hash_by_spec)
    gradient_est = _point_estimate_from_macro(gradient_macro)
    best_of_est = _point_estimate_from_macro(best_of_macro)
    if gradient_est is None or best_of_est is None:
        return None
    return {
        "gradient": gradient_est,
        "best_of_random_cem": best_of_est,
        "delta_point_estimate": gradient_est["point_estimate"] - best_of_est["point_estimate"],
        "below_root_floor": gradient_est["below_root_floor"] or best_of_est["below_root_floor"],
    }


_C4_SUCCESS_THRESHOLD = 0.50
_C4_RATIO_THRESHOLD = 2.0
# PROTOCOL.md §6.3's B_edit = 3 divided by the stratum's d_opt: a success
# forces d_found <= 3, so this is the largest edit ratio any successful
# repair in that stratum could possibly report
# (docs/rock5-instance-registry-prereg.md §7.3).
_C4_MAX_ATTAINABLE_EDIT_RATIO: dict[int, float] = {1: 3.0, 2: 1.5, 3: 1.0}


def c4_verdict(rows: list[dict]) -> dict:
    """PROTOCOL.md §3/§6.3's C4 decision: margin-trained L3 x gradient repair
    success on the budget-feasible registry, and its paired edit-ratio
    quality criterion (median `d_found / d_opt` on successful repairs).

    `success` requires BOTH the bootstrap lower bound to reach 0.50 AND the
    pooled median ratio to reach 2.0 -- neither alone is C4. The per-tier and
    per-`d_opt_stratum` breakdowns below are descriptive ventilation
    (`PLAN.md` §Rules) and never gate `success`, matching `_tier_breakdown`'s
    own convention for C1/C3. `rows` is `load_synthesis`'s output.
    """
    cell_rows = [
        row
        for row in rows
        if row["task"] == "repair" and row["objective"] == "l3_margin" and row["search"] == "gradient"
    ]
    if not cell_rows:
        raise ValidationError(
            "c4_verdict: headline cell task=repair, objective=l3_margin, search=gradient is empty"
        )

    spec_by_instance = _spec_by_instance(cell_rows)
    fsm_hash_by_spec = _fsm_hash_by_spec(cell_rows)

    headline = _rock5_bootstrap_estimate(
        cell_rows, spec_by_instance, fsm_hash_by_spec, stream_label=ROCK5_BOOTSTRAP_STREAM
    )
    if headline is None:
        raise ValidationError("c4_verdict: headline cell produced zero contributing fsm_hash roots")

    median_ratio = _median_ratio(cell_rows, "edit_ratio")
    pooled_median_ratio = _pooled_median_ratio(cell_rows, "edit_ratio")
    n_ratio_instances = _n_ratio_instances(cell_rows)
    # No successful repairs at all is a legitimate -- indeed the most negative --
    # outcome, and the module must be able to REPORT it. Raising here would make
    # the claims code unable to express the very result it exists to measure.
    # PROTOCOL.md §6.3: "failures are counted in the success rate, never folded
    # into the ratio", so an empty ratio set is `None`, and a criterion stated
    # over an empty set is not met.
    ratio_undefined = median_ratio is None

    success_meets_threshold = headline["lower_bound"] >= _C4_SUCCESS_THRESHOLD
    ratio_meets_threshold = (not ratio_undefined) and median_ratio <= _C4_RATIO_THRESHOLD
    success = success_meets_threshold and ratio_meets_threshold

    per_tier: dict[str, dict] = {}
    for tier in TIERS:
        tier_rows = [row for row in cell_rows if row["tier"] == tier]
        if not tier_rows:
            raise ValidationError(f"c4_verdict: tier {tier!r} has zero rows in the headline cell")
        est = _rock5_point_estimate(tier_rows, spec_by_instance, fsm_hash_by_spec)
        if est is None:
            raise ValidationError(f"c4_verdict: tier {tier!r} produced zero contributing fsm_hash roots")
        est["median_edit_ratio"] = _median_ratio(tier_rows, "edit_ratio")
        per_tier[tier] = est

    per_d_opt: dict[str, dict] = {}
    for d, stratum_rows in _rows_by_d_opt_stratum(cell_rows).items():
        if not stratum_rows:
            raise ValidationError(f"c4_verdict: d_opt stratum {d} has zero rows in the headline cell")
        est = _rock5_point_estimate(stratum_rows, spec_by_instance, fsm_hash_by_spec)
        if est is None:
            raise ValidationError(f"c4_verdict: d_opt stratum {d} produced zero contributing fsm_hash roots")
        max_attainable = _C4_MAX_ATTAINABLE_EDIT_RATIO[d]
        est["median_edit_ratio"] = _median_ratio(stratum_rows, "edit_ratio")
        est["max_attainable_edit_ratio"] = max_attainable
        # PROTOCOL.md §6.3 / prereg §7.3: the ratio criterion "bites" (can
        # actually fail) only where the stratum's own arithmetic ceiling
        # exceeds the 2.0 threshold -- true only at d_opt == 1 (ceiling 3.0).
        # At d_opt in {2, 3} the ceiling (1.5, 1.0) already sits at or under
        # 2.0, so no measurement there could ever fail the criterion.
        est["ratio_criterion_vacuous"] = max_attainable <= _C4_RATIO_THRESHOLD
        per_d_opt[str(d)] = est

    return {
        "claim": "C4",
        "success": success,
        "headline": headline,
        "success_conditions": {
            "success_rate_lower_bound_meets_threshold": success_meets_threshold,
            "success_rate_threshold": _C4_SUCCESS_THRESHOLD,
            "lower_bound_minus_threshold": headline["lower_bound"] - _C4_SUCCESS_THRESHOLD,
            "lower_bound_as_fraction_of_threshold": headline["lower_bound"] / _C4_SUCCESS_THRESHOLD,
            "median_edit_ratio": median_ratio,
            "median_edit_ratio_row_pooled": pooled_median_ratio,
            "n_instances_in_ratio": n_ratio_instances,
            "ratio_meets_threshold": ratio_meets_threshold,
            "ratio_threshold": _C4_RATIO_THRESHOLD,
            "ratio_undefined_no_successes": ratio_undefined,
            "median_ratio_as_fraction_of_threshold": (
                None if ratio_undefined else median_ratio / _C4_RATIO_THRESHOLD
            ),
        },
        "per_tier": per_tier,
        "per_d_opt_stratum": per_d_opt,
        "n_contributing_fsm_hash": headline["n_contributing_fsm_hash"],
        "bootstrap": {
            "replications": BOOTSTRAP_REPLICATIONS,
            "alpha": BOOTSTRAP_ALPHA,
            "stream_label": ROCK5_BOOTSTRAP_STREAM,
        },
    }


def c5_verdict(rows: list[dict]) -> dict:
    """PROTOCOL.md §3/§6.2's C5 decision: margin-trained L3 x gradient minus
    margin-trained L3 x best-of-{random, CEM}, at equal FEU, on the
    budget-feasible repair registry.

    The "best of" is selected PER INSTANCE via `_best_of_instance_values`,
    before the instance -> spec -> root reduction runs -- see that
    function's docstring for why this, and not reducing each arm first and
    maxing two scalars, is required. `gradient_replicates` and
    `best_of_replicates` are drawn from the SAME `indices` (§3's pairing
    rule), exactly the pattern `c3_verdict` already uses for its paired
    delta. `rows` is `load_synthesis`'s output.
    """
    l3_repair_rows = [row for row in rows if row["task"] == "repair" and row["objective"] == "l3_margin"]
    gradient_rows = [row for row in l3_repair_rows if row["search"] == "gradient"]
    random_rows = [row for row in l3_repair_rows if row["search"] == "random"]
    cem_rows = [row for row in l3_repair_rows if row["search"] == "cem"]
    if not gradient_rows or not random_rows or not cem_rows:
        raise ValidationError(
            "c5_verdict: headline cells task=repair, objective=l3_margin need all three searches present "
            f"(gradient={len(gradient_rows)}, random={len(random_rows)}, cem={len(cem_rows)})"
        )

    spec_by_instance = _spec_by_instance(l3_repair_rows)
    fsm_hash_by_spec = _fsm_hash_by_spec(l3_repair_rows)

    gradient_macro = _rock5_macro_by_seed(
        _rock5_instance_values(gradient_rows), spec_by_instance, fsm_hash_by_spec
    )
    best_of_values = _best_of_instance_values(
        _rock5_instance_values(random_rows), _rock5_instance_values(cem_rows)
    )
    best_of_macro = _rock5_macro_by_seed(best_of_values, spec_by_instance, fsm_hash_by_spec)
    roots = _common_roots(gradient_macro, best_of_macro)
    if not roots:
        raise ValidationError("c5_verdict: zero contributing fsm_hash roots shared by gradient and best-of")

    indices = _draw_bootstrap_indices(_stream(ROCK5_BOOTSTRAP_STREAM), len(roots), BOOTSTRAP_REPLICATIONS)
    gradient_summary = _arm_summary(gradient_macro, roots, indices)
    best_of_summary = _arm_summary(best_of_macro, roots, indices)

    # The paired difference: `indices` was drawn once above and fed to both
    # arms, so replicate i on each side resampled the identical roots.
    gradient_replicates = _replicate_stats(gradient_macro, roots, indices)
    best_of_replicates = _replicate_stats(best_of_macro, roots, indices)
    delta_replicates = gradient_replicates - best_of_replicates
    delta_lower, delta_upper = _bounds(delta_replicates, BOOTSTRAP_ALPHA)
    point_delta = gradient_summary["point_estimate"] - best_of_summary["point_estimate"]
    success = delta_lower > 0

    def _wrap(summary: dict) -> dict:
        return {
            "point_estimate": summary["point_estimate"],
            "per_checkpoint_success_rate": summary["per_seed_macro_auroc"],
            "checkpoint_dispersion_max_minus_min": summary["dispersion_max_minus_min"],
            "lower_bound": summary["lower_bound"],
            "upper_bound": summary["upper_bound"],
            "n_contributing_fsm_hash": summary["n_contributing_fsm_hash"],
            "below_root_floor": summary["n_contributing_fsm_hash"] < MIN_HELDOUT_FSMS,
        }

    per_tier: dict[str, dict] = {}
    for tier in TIERS:
        entry = _c5_paired_point_estimate(
            [row for row in gradient_rows if row["tier"] == tier],
            [row for row in random_rows if row["tier"] == tier],
            [row for row in cem_rows if row["tier"] == tier],
            spec_by_instance,
            fsm_hash_by_spec,
        )
        if entry is None:
            raise ValidationError(f"c5_verdict: tier {tier!r} has zero rows for gradient, random or cem")
        per_tier[tier] = entry

    per_d_opt: dict[str, dict] = {}
    gradient_by_d = _rows_by_d_opt_stratum(gradient_rows)
    random_by_d = _rows_by_d_opt_stratum(random_rows)
    cem_by_d = _rows_by_d_opt_stratum(cem_rows)
    for d in (1, 2, 3):
        entry = _c5_paired_point_estimate(
            gradient_by_d[d], random_by_d[d], cem_by_d[d], spec_by_instance, fsm_hash_by_spec
        )
        if entry is None:
            raise ValidationError(f"c5_verdict: d_opt stratum {d} has zero rows for gradient, random or cem")
        per_d_opt[str(d)] = entry

    return {
        "claim": "C5",
        "success": success,
        "headline": {
            "gradient": _wrap(gradient_summary),
            "best_of_random_cem": _wrap(best_of_summary),
        },
        "delta_gradient_minus_best_of": {
            "point_estimate": point_delta,
            "lower_bound": delta_lower,
            "upper_bound": delta_upper,
        },
        "success_conditions": {
            "lower_bound_exceeds_zero": success,
            "threshold": 0.0,
            "lower_bound_minus_threshold": delta_lower,
        },
        "per_tier": per_tier,
        "per_d_opt_stratum": per_d_opt,
        "n_contributing_fsm_hash": len(roots),
        "bootstrap": {
            "replications": BOOTSTRAP_REPLICATIONS,
            "alpha": BOOTSTRAP_ALPHA,
            "stream_label": ROCK5_BOOTSTRAP_STREAM,
        },
    }


_C6_SUCCESS_THRESHOLD = 0.50
_C6_RATIO_THRESHOLD = 1.5
# docs/rock5-engine-readings.md §3.2: 24 hits / 24 000 draws on the fit-split
# pilot (8 specs x 3 000 draws at horizon 22) -- printed beside the verdict
# the same way §3 prints C1-int's random null of 0.25.
_C6_RANDOM_NULL = 0.001000
_ROCK5_PLANNING_HORIZONS: tuple[int, ...] = (14, 22, 30)


def c6_verdict(rows: list[dict]) -> dict:
    """PROTOCOL.md §3/§6.3's C6 decision: margin-trained L3 x gradient
    planning success on the goal-feasible registry, and the plan-length
    ratio criterion that docs/rock5-instance-registry-prereg.md §7.2 proves
    is vacuous on this corpus (never gates `success`, unlike C4's ratio).

    Ventilated by horizon rather than by tier: `synthesis._planning_row`
    always emits `tier=""` for `task="planning"` rows, so a per-tier
    breakdown would be one meaningless "" bucket -- horizon is the axis this
    registry actually varies over (docs/rock5-instance-registry-prereg.md
    §3). `rows` is `load_synthesis`'s output.
    """
    cell_rows = [
        row
        for row in rows
        if row["task"] == "planning" and row["objective"] == "l3_margin" and row["search"] == "gradient"
    ]
    if not cell_rows:
        raise ValidationError(
            "c6_verdict: headline cell task=planning, objective=l3_margin, search=gradient is empty"
        )

    spec_by_instance = _spec_by_instance(cell_rows)
    fsm_hash_by_spec = _fsm_hash_by_spec(cell_rows)

    headline = _rock5_bootstrap_estimate(
        cell_rows, spec_by_instance, fsm_hash_by_spec, stream_label=ROCK5_BOOTSTRAP_STREAM
    )
    if headline is None:
        raise ValidationError("c6_verdict: headline cell produced zero contributing fsm_hash roots")

    median_ratio = _median_ratio(cell_rows, "plan_length_ratio")
    pooled_median_ratio = _pooled_median_ratio(cell_rows, "plan_length_ratio")
    n_ratio_instances = _n_ratio_instances(cell_rows)
    # No successful plans at all is a legitimate -- indeed the most negative --
    # outcome, and the module must be able to REPORT it. Raising here would make
    # the claims code unable to express the very result it exists to measure.
    # PROTOCOL.md §6.3: "failures are counted in the success rate, never folded
    # into the ratio", so an empty ratio set is `None`, and a criterion stated
    # over an empty set is not met.
    ratio_undefined = median_ratio is None

    success_meets_threshold = headline["lower_bound"] >= _C6_SUCCESS_THRESHOLD
    ratio_meets_threshold = (not ratio_undefined) and median_ratio <= _C6_RATIO_THRESHOLD
    # docs/rock5-instance-registry-prereg.md §7.2: every held-out spec carries
    # goal.k == 6 and len_opt in {4, 5} (measured), so the maximum attainable
    # len_found / len_opt over the ENTIRE registry is exactly 1.500000 --
    # equal to the threshold, never above it. The ratio half of C6 cannot
    # fail on this corpus. It is still APPLIED, because PROTOCOL.md §3 states
    # C6's rule as a conjunction and R1 forbids dropping half of a frozen
    # decision rule -- even a half that cannot bite. Applying an unfailable
    # criterion is free; removing it would turn a free safety check into a
    # blind spot the day the ratio computation misbehaves. What the vacuity
    # changes is the REPORTING, not the rule: `ratio_criterion_vacuous` below
    # says so, so C6 is never credited with clearing two criteria.
    success = success_meets_threshold and ratio_meets_threshold

    per_horizon: dict[str, dict] = {}
    for horizon in _ROCK5_PLANNING_HORIZONS:
        horizon_rows = [row for row in cell_rows if row["horizon"] == str(horizon)]
        if not horizon_rows:
            raise ValidationError(f"c6_verdict: horizon {horizon} has zero rows in the headline cell")
        est = _rock5_point_estimate(horizon_rows, spec_by_instance, fsm_hash_by_spec)
        if est is None:
            raise ValidationError(f"c6_verdict: horizon {horizon} produced zero contributing fsm_hash roots")
        per_horizon[str(horizon)] = est

    return {
        "claim": "C6",
        "success": success,
        "headline": headline,
        "success_conditions": {
            "success_rate_lower_bound_meets_threshold": success_meets_threshold,
            "success_rate_threshold": _C6_SUCCESS_THRESHOLD,
            "lower_bound_minus_threshold": headline["lower_bound"] - _C6_SUCCESS_THRESHOLD,
            "lower_bound_as_fraction_of_threshold": headline["lower_bound"] / _C6_SUCCESS_THRESHOLD,
            "median_plan_length_ratio": median_ratio,
            "median_plan_length_ratio_row_pooled": pooled_median_ratio,
            "n_instances_in_ratio": n_ratio_instances,
            "ratio_threshold": _C6_RATIO_THRESHOLD,
            "ratio_meets_threshold": ratio_meets_threshold,
            "ratio_undefined_no_successes": ratio_undefined,
            "median_ratio_as_fraction_of_threshold": (
                None if ratio_undefined else median_ratio / _C6_RATIO_THRESHOLD
            ),
        },
        "ratio_criterion_vacuous": True,
        "ratio_criterion_vacuous_reason": (
            "every held-out spec carries goal.k == 6 and len_opt in {4, 5} (measured); the maximum "
            "attainable len_found / len_opt over the entire goal-feasible registry is exactly "
            "1.500000, equal to the 1.5 threshold, so this criterion cannot fail on this corpus "
            "(docs/rock5-instance-registry-prereg.md §7.2). C6 is never reported as having cleared "
            "two criteria."
        ),
        "random_null": _C6_RANDOM_NULL,
        "tier_ventilation": (
            "not applicable: synthesis.py's _planning_row always emits tier='' for task=planning rows "
            "(PROTOCOL.md's tier axis is a repair/detection concept); ventilated by horizon instead, "
            "the axis the planning registry actually varies over"
        ),
        "per_horizon": per_horizon,
        "n_contributing_fsm_hash": headline["n_contributing_fsm_hash"],
        "bootstrap": {
            "replications": BOOTSTRAP_REPLICATIONS,
            "alpha": BOOTSTRAP_ALPHA,
            "stream_label": ROCK5_BOOTSTRAP_STREAM,
        },
    }


def run_rock5_claims(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict:
    """Load `results/synthesis.csv`, compute C4/C5/C6, write and return
    `results/claims_rock5.json` (sorted keys, indent 2, trailing newline) --
    the same convention `run_claims` uses for `results/claims_rock3.json`.
    """
    rows = load_synthesis(results_dir / "synthesis.csv")
    result = {
        "c4": c4_verdict(rows),
        "c5": c5_verdict(rows),
        "c6": c6_verdict(rows),
    }
    out_path = results_dir / "claims_rock5.json"
    out_path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result

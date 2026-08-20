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

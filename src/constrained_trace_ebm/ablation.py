"""Attribution ablation on the already-measured C1-int registry
(PROTOCOL.md §4.1). **Not itself a pre-registered claim** -- the reading
rule below was declared in full, and frozen, before this module was ever
run.

**What this re-scores.** The same 30-root x 3-seed intervention registry
`evaluation.run_evaluation` already scored into `results/intervention.csv`,
under the same three `global` HEAD checkpoints -- but with the
*specification-property* channel (`spec_properties`, `slot_mask`) permuted
across rows by a fixed derangement, while every other input (`event_dist`,
`step_mask`, `state_marginal`, `spec_transitions`, `spec_labels`) stays row
`i`'s own trace and own FSM, untouched. If the energy reads the property
channel the same way regardless of *which* row it came from (does not use
it in a trace-specific way), permuting it should not move the flip/neither
counts outside their pre-declared bands; if it does, the energy is reading
the channel, just not -- per C1-int's own failure -- in a way that tracks
the A/B `Never` contrast correctly. `R_A_TEXT`/`R_B_TEXT`/`R_C_TEXT` are the
three frozen verdicts this distinction resolves to.

**One donor per row, for both sides.** Row `i`'s donor is
`ordered[sigma[i]]`, where `ordered` is the registry sorted by `fsm_hash`
ascending (index `i` <-> `intervention_root_id` `f"int{i:02d}"`, exactly
`evaluation._intervention_root_ids`'s own convention) and `sigma` is a
derangement of `range(30)` drawn from `claims._stream(2)`. The SAME donor
supplies both the A-side and the B-side property tensors -- never two
different donors for the two sides -- so the permuted A/B contrast still
isolates exactly one `Never` difference (the donor's own), matching the
structure `intervention.py`'s module docstring argues C1-int needs.

**The reading rule is frozen; this run never adjusts it.**
`FLIP_BAND`/`NEITHER_BAND` are the already-published flip/neither counts
(7, 6) +/- 2 binomial standard errors, computed and declared before this
module was ever executed; `_classify` only ever compares the permuted
counts against them, never recomputes or nudges them.

**Touches nothing else.** Reads the frozen corpus, `training_runs.json`,
the three frozen `global` checkpoints, and `results/intervention.csv`
(read-only, for the "before" comparison); writes only
`results/ablation_c1int.json` and `results/ablation_c1int.csv`. No
checkpoint is retrained and no other results file is modified.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import torch

from constrained_trace_ebm import claims, config, dataset, evaluation, train
from constrained_trace_ebm.features import (
    encode_events,
    encode_spec,
    hard_state_marginal,
)
from constrained_trace_ebm.fsm import Spec
from constrained_trace_ebm.intervention import InterventionQuadruple
from constrained_trace_ebm.model import EnergyModel

DEFAULT_RESULTS_DIR = Path("results")

# claims._stream(0) is C1's bootstrap, claims._stream(1) is C1-int's -- this
# ablation draws its permutation from its own, third, label.
RNG_STREAM_LABEL = 2

ABLATION_CSV_COLUMNS: tuple[str, ...] = (
    "intervention_root_id", "checkpoint_seed", "fsm_hash", "donor_root_id", "donor_fsm_hash",
    "energy_a_x", "energy_a_y", "energy_b_x", "energy_b_y", "rank_a_ok", "rank_b_ok", "flip",
)

# ---------------------------------------------------------------------------
# The frozen reading rule -- declared before any ablation number existed.
# Do NOT recompute or adjust: see the module docstring.
# ---------------------------------------------------------------------------

OBSERVED_FLIP_COUNT = 7  # results/intervention.csv, already published
OBSERVED_NEITHER_COUNT = 6
FLIP_BAND = (2, 12)  # 7 +- 2*sqrt(90*p*(1-p)), p=7/90, sigma=2.5408 -> [1.918, 12.082]
NEITHER_BAND = (2, 10)  # 6 +- 2*sigma, p=6/90, sigma=2.3664 -> [1.267, 10.733]

R_A_TEXT = (
    "R-a: the permuted flip and neither counts both stay inside their pre-declared bands. The energy "
    "does not use the specification channel in a trace-specific way: C1-int fails because the channel "
    "is not used that way, and C1 passes on trace statistics."
)
R_B_TEXT = (
    "R-b: the permuted flip and neither counts both fall outside their pre-declared bands. The energy "
    "reads the specification channel in a trace-specific way, so the C1-int failure is a sign or "
    "calibration problem rather than non-use -- a different statement."
)
R_C_TEXT = (
    "R-c: exactly one of the two permuted counts falls outside its pre-declared band. The ablation is "
    "ambiguous and is published as ambiguous, with both counts."
)
READING_TEXT: dict[str, str] = {"R-a": R_A_TEXT, "R-b": R_B_TEXT, "R-c": R_C_TEXT}


def _classify(flip_count: int, neither_count: int) -> str:
    """The module docstring's reading rule, applied to the PERMUTED counts.
    Both bands are inclusive."""
    flip_in_band = FLIP_BAND[0] <= flip_count <= FLIP_BAND[1]
    neither_in_band = NEITHER_BAND[0] <= neither_count <= NEITHER_BAND[1]
    if flip_in_band and neither_in_band:
        return "R-a"
    if not flip_in_band and not neither_in_band:
        return "R-b"
    return "R-c"


# ---------------------------------------------------------------------------
# The permutation.
# ---------------------------------------------------------------------------


def _build_permutation() -> list[int]:
    """A derangement of `range(30)` (`claims.C1_INT_ROOT_COUNT`), drawn from
    `claims._stream(RNG_STREAM_LABEL)` and redrawn (same generator, next
    draw in the same stream) until no index is a fixed point. Deterministic:
    two calls return the identical permutation, since `claims._stream` is a
    pure function of `(config.EVAL_SEED, RNG_STREAM_LABEL)`.
    """
    n = claims.C1_INT_ROOT_COUNT
    rng = claims._stream(RNG_STREAM_LABEL)
    while True:
        candidate = rng.permutation(n)
        if all(int(candidate[i]) != i for i in range(n)):
            return candidate.tolist()


def _ordered_quadruples(registry: Sequence[InterventionQuadruple]) -> list[InterventionQuadruple]:
    """The registry's 30 quadruples ordered by `fsm_hash` ascending. Index
    `i` in this list is exactly the root `evaluation._intervention_root_ids`
    labels `f"int{i:02d}"`, since both sort the identical `fsm_hash` set the
    same way -- so `sigma[i]` (an index into THIS list) and the
    `intervention_root_id` of `sigma[i]`'s quadruple name the same donor.
    """
    by_hash = {q.fsm_hash: q for q in registry}
    return [by_hash[h] for h in sorted(by_hash)]


# ---------------------------------------------------------------------------
# Model inputs and scoring. Reuses `features.py`'s encoders and
# `EnergyModel.forward` exactly as `evaluation._score_trace_under_spec`
# does -- never a second forward-pass implementation -- just parameterized
# over two specs (dynamics vs. donor) instead of one.
# ---------------------------------------------------------------------------


def _model_inputs(dynamics_spec: Spec, donor_spec: Spec, events: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """Batch-of-1 `EnergyModel.forward` inputs (global arm). `event_dist`,
    `step_mask`, `state_marginal`, `spec_transitions`, `spec_labels` all
    come from `dynamics_spec`'s FSM and `events` -- the row's own trace and
    own FSM, never permuted. `spec_properties`/`slot_mask` come from
    `donor_spec` alone. Passing `donor_spec = dynamics_spec` reproduces the
    original (unpermuted) registry scoring exactly.
    """
    event_dist = encode_events(events).unsqueeze(0)
    step_mask = torch.ones(1, len(events), dtype=torch.float64)
    state_marginal = hard_state_marginal(dynamics_spec.fsm, events).unsqueeze(0)
    dynamics_feats = encode_spec(dynamics_spec)
    donor_feats = encode_spec(donor_spec)
    return {
        "event_dist": event_dist,
        "step_mask": step_mask,
        "state_marginal": state_marginal,
        "spec_transitions": dynamics_feats.transitions.unsqueeze(0),
        "spec_labels": dynamics_feats.labels.unsqueeze(0),
        "spec_properties": donor_feats.properties.unsqueeze(0),
        "slot_mask": donor_feats.slot_mask.unsqueeze(0),
    }


def _build_row_inputs(row: InterventionQuadruple, donor: InterventionQuadruple) -> dict[str, dict[str, torch.Tensor]]:
    """The four `_model_inputs` dicts for one registry row scored against
    one donor -- `"a_x"`/`"a_y"` take their `spec_properties`/`slot_mask`
    from `donor.spec_a`, `"b_x"`/`"b_y"` from `donor.spec_b`. Both sides come
    from the SAME `donor` argument: this function has no way to take two
    different donors for the two sides, which is the whole point of the
    "one donor row supplies BOTH A and B" contract.
    """
    return {
        "a_x": _model_inputs(row.spec_a, donor.spec_a, row.x),
        "a_y": _model_inputs(row.spec_a, donor.spec_a, row.y),
        "b_x": _model_inputs(row.spec_b, donor.spec_b, row.x),
        "b_y": _model_inputs(row.spec_b, donor.spec_b, row.y),
    }


def _score_row(model: EnergyModel, row: InterventionQuadruple, donor: InterventionQuadruple) -> dict[str, float]:
    """`{"a_x": E'_A(x), "a_y": E'_A(y), "b_x": E'_B(x), "b_y": E'_B(y)}` for
    one row against one donor. Caller must already hold `model.eval()` and
    `torch.no_grad()`."""
    inputs = _build_row_inputs(row, donor)
    return {key: model(**value).energy.item() for key, value in inputs.items()}


# ---------------------------------------------------------------------------
# Descriptive statistics: the 4-cell decomposition, the delta, and the
# before/after comparison against the ORIGINAL results/intervention.csv.
# ---------------------------------------------------------------------------


def _decomposition(rows: Sequence[dict]) -> dict[str, int]:
    """Counts of the four `(rank_a_ok, rank_b_ok)` cells. `"true_true"` is
    the flip cell; `"false_false"` is the neither cell."""
    counts = Counter((row["rank_a_ok"], row["rank_b_ok"]) for row in rows)
    return {
        "true_true": counts[(True, True)],
        "true_false": counts[(True, False)],
        "false_true": counts[(False, True)],
        "false_false": counts[(False, False)],
    }


def _delta(energy_a_x: float, energy_a_y: float, energy_b_x: float, energy_b_y: float) -> float:
    """`(E_A(y) - E_A(x)) - (E_B(y) - E_B(x))`. Identically 0 whenever
    `E_A(y) == E_B(y)` and `E_A(x) == E_B(x)` -- in particular under a
    strictly spec-blind energy, where the A-side and B-side scores of a
    trace never differ at all."""
    return (energy_a_y - energy_a_x) - (energy_b_y - energy_b_x)


def _delta_summary(deltas: Sequence[float]) -> dict[str, float]:
    abs_deltas = [abs(d) for d in deltas]
    return {
        "min_abs": min(abs_deltas),
        "median_abs": statistics.median(abs_deltas),
        "max_abs": max(abs_deltas),
    }


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------


def run_ablation(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict:
    """Re-score the frozen 30-root x 3-seed C1-int registry with its
    specification-property channel permuted (module docstring), write
    `results_dir/ablation_c1int.json` and `.csv`, and return the JSON
    payload. Reads `results_dir/intervention.csv` and
    `results_dir/training_runs.json`, and the three frozen `global`
    checkpoints under `train.DEFAULT_CHECKPOINT_DIR`; writes nothing else
    and retrains nothing.
    """
    torch.set_num_threads(config.TORCH_THREADS)
    results_dir = Path(results_dir)
    corpus = dataset.load_corpus()
    registry = corpus.registry

    root_id_by_hash = evaluation._intervention_root_ids(registry)
    ordered = _ordered_quadruples(registry)
    assert len(ordered) == claims.C1_INT_ROOT_COUNT, (
        f"_ordered_quadruples: expected {claims.C1_INT_ROOT_COUNT} registry quadruples, got {len(ordered)}"
    )

    # PROTOCOL.md §4.1 unambiguity: spec_a/spec_b share one FSM, so their
    # encoded transitions/labels must already be bit-identical -- verified
    # here, not assumed, so "row i's own FSM" is unambiguous below.
    for q in ordered:
        feats_a, feats_b = encode_spec(q.spec_a), encode_spec(q.spec_b)
        assert torch.equal(feats_a.transitions, feats_b.transitions), (
            f"fsm_hash={q.fsm_hash}: spec_a/spec_b encoded transitions differ"
        )
        assert torch.equal(feats_a.labels, feats_b.labels), (
            f"fsm_hash={q.fsm_hash}: spec_a/spec_b encoded labels differ"
        )

    sigma = _build_permutation()
    assert len(sigma) == len(ordered) and all(sigma[i] != i for i in range(len(sigma))), (
        "_build_permutation did not return a derangement"
    )

    checkpoints = [
        c
        for c in evaluation._load_checkpoints(train.DEFAULT_CHECKPOINT_DIR, results_dir / "training_runs.json")
        if c.arm == "global"
    ]
    assert len(checkpoints) == len(config.MODEL_SEEDS), (
        f"expected {len(config.MODEL_SEEDS)} global checkpoints, got {len(checkpoints)}"
    )
    assert len({c.grid_index for c in checkpoints}) == 1, (
        f"global checkpoints disagree on grid_index: {[c.grid_index for c in checkpoints]}"
    )

    permuted_rows: list[dict] = []
    for ckpt in checkpoints:
        model = ckpt.build_model()
        model.eval()
        with torch.no_grad():
            for i, row in enumerate(ordered):
                donor = ordered[sigma[i]]
                energies = _score_row(model, row, donor)
                rank_a_ok = energies["a_x"] < energies["a_y"]
                rank_b_ok = energies["b_x"] > energies["b_y"]
                permuted_rows.append(
                    {
                        "intervention_root_id": root_id_by_hash[row.fsm_hash],
                        "checkpoint_seed": ckpt.model_seed,
                        "fsm_hash": row.fsm_hash,
                        "donor_root_id": root_id_by_hash[donor.fsm_hash],
                        "donor_fsm_hash": donor.fsm_hash,
                        "energy_a_x": energies["a_x"],
                        "energy_a_y": energies["a_y"],
                        "energy_b_x": energies["b_x"],
                        "energy_b_y": energies["b_y"],
                        "rank_a_ok": rank_a_ok,
                        "rank_b_ok": rank_b_ok,
                        "flip": rank_a_ok and rank_b_ok,
                    }
                )

    expected_rows = claims.C1_INT_ROOT_COUNT * len(config.MODEL_SEEDS)
    assert len(permuted_rows) == expected_rows, f"expected {expected_rows} permuted rows, got {len(permuted_rows)}"

    permuted_rows.sort(key=lambda r: (r["intervention_root_id"], r["checkpoint_seed"]))
    evaluation._write_csv(results_dir / "ablation_c1int.csv", permuted_rows, ABLATION_CSV_COLUMNS)

    original_by_key = {
        (r["intervention_root_id"], r["checkpoint_seed"]): r
        for r in claims.load_intervention(results_dir / "intervention.csv")
    }
    original_rows = list(original_by_key.values())
    assert len(original_rows) == expected_rows, (
        f"results/intervention.csv has {len(original_rows)} rows, expected {expected_rows}"
    )

    decomposition_before = _decomposition(original_rows)
    decomposition_after = _decomposition(permuted_rows)
    flip_count_before = decomposition_before["true_true"]
    flip_count_after = decomposition_after["true_true"]
    neither_count_before = decomposition_before["false_false"]
    neither_count_after = decomposition_after["false_false"]

    assert flip_count_before == OBSERVED_FLIP_COUNT, (
        f"results/intervention.csv's flip count is {flip_count_before}, not the published "
        f"OBSERVED_FLIP_COUNT={OBSERVED_FLIP_COUNT} -- has intervention.csv changed since publication?"
    )
    assert neither_count_before == OBSERVED_NEITHER_COUNT, (
        f"results/intervention.csv's neither count is {neither_count_before}, not the published "
        f"OBSERVED_NEITHER_COUNT={OBSERVED_NEITHER_COUNT} -- has intervention.csv changed since publication?"
    )

    paired = [(row, original_by_key[(row["intervention_root_id"], row["checkpoint_seed"])]) for row in permuted_rows]
    cells_changed = sum(
        1
        for row, orig in paired
        if (row["rank_a_ok"], row["rank_b_ok"]) != (orig["rank_a_ok"], orig["rank_b_ok"])
    )
    energy_fields = ("energy_a_x", "energy_a_y", "energy_b_x", "energy_b_y")
    energies_changed = sum(1 for row, orig in paired for field in energy_fields if row[field] != orig[field])

    deltas_before = [_delta(r["energy_a_x"], r["energy_a_y"], r["energy_b_x"], r["energy_b_y"]) for r in original_rows]
    deltas_after = [_delta(r["energy_a_x"], r["energy_a_y"], r["energy_b_x"], r["energy_b_y"]) for r in permuted_rows]

    reading = _classify(flip_count_after, neither_count_after)

    per_seed_flip_rate_after = {
        str(seed): sum(1 for r in permuted_rows if r["checkpoint_seed"] == seed and r["flip"]) / claims.C1_INT_ROOT_COUNT
        for seed in config.MODEL_SEEDS
    }

    payload = {
        "permutation": sigma,
        "derangement_verified": True,
        "decomposition_before": decomposition_before,
        "decomposition_after": decomposition_after,
        "flip_count_before": flip_count_before,
        "flip_count_after": flip_count_after,
        "neither_count_before": neither_count_before,
        "neither_count_after": neither_count_after,
        "flip_band": list(FLIP_BAND),
        "neither_band": list(NEITHER_BAND),
        "reading": reading,
        "reading_text": READING_TEXT[reading],
        "cells_changed": cells_changed,
        "energies_changed": energies_changed,
        "delta_stats": {"before": _delta_summary(deltas_before), "after": _delta_summary(deltas_after)},
        "per_seed_flip_rate_after": per_seed_flip_rate_after,
        "provenance": {
            "git_commit": train._git("rev-parse", "HEAD"),
            "config_hash": config.FrozenConfig().config_hash(),
            "corpus_manifest_commit": corpus.manifest["git_commit"],
            "checkpoint_sha256": {str(c.model_seed): c.sha256 for c in checkpoints},
            "checkpoint_grid_index": checkpoints[0].grid_index,
            "eval_seed": config.EVAL_SEED,
            "rng_stream_label": RNG_STREAM_LABEL,
        },
    }

    evaluation._write_json(results_dir / "ablation_c1int.json", payload)
    return payload

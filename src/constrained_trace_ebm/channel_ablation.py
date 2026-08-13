"""Cycle 2, R-c -- dynamic-channel permutation, symmetric to the Rock 3
property ablation (`docs/attribution-prereg.md` §1). This module implements
§1 exactly; the design, the bands and the reading rule are frozen there and
are never adjusted here.

**What this re-scores.** `results/detection.csv`'s global arm, re-scored on
the same `test_structural` full-length pairs under four permutation arms.
The model's inputs fall into three channels -- **trace** (`event_dist`,
`step_mask`, never permuted), **dynamics** (`state_marginal`,
`spec_transitions`, `spec_labels`) and **property** (`spec_properties`,
`slot_mask`) -- and each arm replaces zero, one or both of the non-trace
channels with a donor pair's own tensors:

| arm | dynamics | property |
|---|---|---|
| `identity` | own | own |
| `dynamics` | donor | own |
| `property` | own | donor |
| `both` | donor | donor |

**Donor tensors are taken wholesale, never recomputed under a stranger's
FSM** (pre-registration §1.2): the donor's `state_marginal` is its OWN
marginal, computed on its OWN trace under its OWN FSM -- recomputing this
row's trace under the donor's FSM would produce a marginal dominated by the
sink (a trace is generally not a legal walk of a stranger's FSM), which would
make an AUROC collapse ambiguous between "the model uses the channel" and
"the input went out of distribution". `train.FeatureCache.marginal` and
`.spec_features` already have exactly this shape -- both are keyed by
`(parent_pair_hash, side)` / `spec_id` alone, never by which row is asking --
so fetching a donor's tensors through the shared cache is the identical call
with the donor's own identity in it, not a second code path.

**One derangement per horizon stratum** (`state_marginal` is `[T+1, 11]`, so
donor and row must share `T`), drawn from `claims._stream(RNG_STREAM_LABEL)`
(label 3 -- distinct from C1's 0, C1-int's 1, and the Rock 3 property
ablation's 2) and redrawn per stratum until no fixed point. The mapping is
keyed only by `parent_pair_hash`, never by side or by which channel is
asking, so the SAME donor supplies a row's positive and negative member, and
both channels in the `both` arm -- and the SAME derangement supplies every
arm and every checkpoint seed, so the four arms are a paired comparison.

**Identity control is a hard gate, not a convention**: arm `identity` (donor
= self on both channels) must reproduce `results/detection.csv`'s global-arm
`auroc`, `paired_ranking_accuracy`, `mean_energy_pos` and `mean_energy_neg`
bit for bit -- `run_channel_ablation` raises `ValidationError` naming the
worst discrepancy if it does not, before the other three arms' compute is
even spent (`_check_identity_control`).

**The reading rule, the bands and the four outcome texts are frozen** by the
pre-registration and are never recomputed, adjusted or nudged here --
`SURVIVES_AT`/`COLLAPSES_AT` are copied verbatim from already-published
numbers (C1's own floor; the event-only control's published upper bound).
`_classify_reading` evaluates the four outcomes in the pre-registration's own
listed order, first match wins. Note that `CORPUS_ARTEFACT`'s condition
("dynamics, property and both all survive") is a strict subset of
`NOT_A_DYNAMICS_SCORER`'s ("dynamics survives"), and the latter is checked
first in that listed order -- so `CORPUS_ARTEFACT` can never itself become
`reading`, only ever appear in `reading_branches_matched`. This is not a bug
introduced here: it is the frozen listed order, applied literally, and is
reported rather than silently resolved (see `_classify_reading`'s docstring).

**Touches nothing else.** Reads the frozen corpus, `training_runs.json`, the
three frozen `global` checkpoints, and `results/detection.csv` (read-only,
for the identity control); writes only `results/channel_ablation.json` and
`results/channel_ablation.csv`. No checkpoint is retrained and no other
results file is modified.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch

from constrained_trace_ebm import claims, config, dataset, evaluation, train
from constrained_trace_ebm.features import encode_events
from constrained_trace_ebm.model import EnergyModel
from constrained_trace_ebm.pairs import PrefixPair
from constrained_trace_ebm.validate import ValidationError

DEFAULT_RESULTS_DIR = Path("results")

# claims._stream(0) is C1's bootstrap, claims._stream(1) is C1-int's,
# claims._stream(2) is the Rock 3 property ablation's -- this experiment
# draws its permutation from its own, fourth, label (pre-registration §1.3).
RNG_STREAM_LABEL = 3

ARMS: tuple[str, ...] = ("identity", "dynamics", "property", "both")

CHANNEL_ABLATION_CSV_COLUMNS: tuple[str, ...] = (
    "arm",
    "spec_id",
    "tier",
    "checkpoint_seed",
    "fsm_hash",
    "donor_pair_count",
    "n_pairs",
    "auroc",
    "mean_energy_pos",
    "mean_energy_neg",
)

# ---------------------------------------------------------------------------
# The frozen reading rule (pre-registration §1.4). Do NOT recompute or
# adjust: both bounds are already-published numbers, not chosen here.
# ---------------------------------------------------------------------------

SURVIVES_AT = 0.75  # C1's own pre-registered floor
COLLAPSES_AT = 0.544759  # the event-only control's published upper bound

SHORTCUT_CONFIRMED = "shortcut-confirmed"
NOT_A_DYNAMICS_SCORER = "not-a-dynamics-scorer"
CORPUS_ARTEFACT = "corpus-artefact"
PARTIAL = "partial"

SHORTCUT_CONFIRMED_TEXT = (
    "shortcut-confirmed: the dynamics-permuted arm collapsed to the event-only control's published "
    "upper bound while the property-permuted arm survived C1's own floor. C1 rests on the dynamics "
    "channel -- state marginal, transitions and labels -- which is identical between any two "
    "specifications of the same root by construction, so C1-int's near-zero double-flip rate follows "
    "mechanically rather than from a sign or calibration problem."
)
NOT_A_DYNAMICS_SCORER_TEXT = (
    "not-a-dynamics-scorer: the dynamics-permuted arm survived C1's own floor, so C1 does not rest on "
    "the dynamics channel alone. Under-training returns as the leading candidate for C1-int's failure, "
    "and R-d (the 15,000-step learning curve) is gated open."
)
CORPUS_ARTEFACT_TEXT = (
    "corpus-artefact: the dynamics-permuted, property-permuted and both-permuted arms all survived, so "
    "the model scores from the trace alone plus something correlated with the label -- to be handled "
    "before anything else, R-d included. This is in tension with the event-only model, which receives "
    "only the trace and tops out at 0.539392: a global model with both structural channels scrambled "
    "matching or beating a trace-only-trained model would be extraordinary, so the first hypothesis to "
    "rule out is a defect in the permutation machinery itself, not a discovery."
)
PARTIAL_TEXT = (
    "partial: no arm combination matched shortcut-confirmed, not-a-dynamics-scorer or corpus-artefact "
    "in the pre-registration's listed priority order. Published as partial/ambiguous, with all four raw "
    "arm AUROCs."
)
OUTCOME_TEXT: dict[str, str] = {
    SHORTCUT_CONFIRMED: SHORTCUT_CONFIRMED_TEXT,
    NOT_A_DYNAMICS_SCORER: NOT_A_DYNAMICS_SCORER_TEXT,
    CORPUS_ARTEFACT: CORPUS_ARTEFACT_TEXT,
    PARTIAL: PARTIAL_TEXT,
}


def _classify_arm(median_macro_auroc: float) -> str:
    """Per-arm verdict (pre-registration §1.4). Both bounds are inclusive."""
    if median_macro_auroc >= SURVIVES_AT:
        return "survives"
    if median_macro_auroc <= COLLAPSES_AT:
        return "collapses"
    return "partial"


def _classify_reading(verdicts: dict[str, str]) -> tuple[str, list[str]]:
    """The pre-registration's four-way reading, evaluated in ITS listed
    order -- first match wins, exactly as frozen (no reordering by
    specificity). `CORPUS_ARTEFACT`'s condition is a strict subset of
    `NOT_A_DYNAMICS_SCORER`'s (any verdicts where dynamics, property AND both
    all survive also satisfy "dynamics survives" on its own), and
    `NOT_A_DYNAMICS_SCORER` is checked first -- so `CORPUS_ARTEFACT` can
    never itself be returned as `reading`. That is the frozen listed order
    applied literally, not a defect introduced here. The second return value
    lists every condition that independently evaluated true, in listed
    order, so an overlapping match (like this one) stays visible in the
    output instead of being silently resolved away.
    """
    conditions: list[tuple[str, bool]] = [
        (SHORTCUT_CONFIRMED, verdicts["dynamics"] == "collapses" and verdicts["property"] == "survives"),
        (NOT_A_DYNAMICS_SCORER, verdicts["dynamics"] == "survives"),
        (
            CORPUS_ARTEFACT,
            verdicts["dynamics"] == "survives"
            and verdicts["property"] == "survives"
            and verdicts["both"] == "survives",
        ),
    ]
    matched = [name for name, hit in conditions if hit]
    if not matched:
        return PARTIAL, [PARTIAL]
    return matched[0], matched


# ---------------------------------------------------------------------------
# The permutation: one derangement per horizon stratum.
# ---------------------------------------------------------------------------


def _pair_hashes_by_horizon(examples: Sequence[PrefixPair]) -> dict[int, list[str]]:
    """`parent_pair_hash`, grouped by horizon and sorted ascending within
    each group -- the stable per-horizon ordering a derangement's index `i`
    refers to (mirrors `ablation._ordered_quadruples`'s fsm_hash-ascending
    convention for the registry)."""
    by_horizon: dict[int, list[str]] = defaultdict(list)
    for e in examples:
        by_horizon[e.horizon].append(e.parent_pair_hash)
    return {horizon: sorted(hashes) for horizon, hashes in by_horizon.items()}


def _build_permutations(ordered_by_horizon: dict[int, list[str]]) -> dict[int, list[int]]:
    """One derangement per horizon, drawn from `claims._stream(RNG_STREAM_LABEL)`
    in ascending-horizon order and redrawn (same generator, next draw in the
    same stream) until no fixed point. Deterministic: two calls given the
    same `ordered_by_horizon` return identical permutations, since
    `claims._stream` is a pure function of `(config.EVAL_SEED,
    RNG_STREAM_LABEL)` and horizons are always visited in the same sorted
    order.
    """
    rng = claims._stream(RNG_STREAM_LABEL)
    permutations: dict[int, list[int]] = {}
    for horizon in sorted(ordered_by_horizon):
        n = len(ordered_by_horizon[horizon])
        while True:
            candidate = rng.permutation(n)
            if all(int(candidate[i]) != i for i in range(n)):
                permutations[horizon] = candidate.tolist()
                break
    return permutations


def _donor_mapping(
    by_hash: dict[str, PrefixPair],
    ordered_by_horizon: dict[int, list[str]],
    permutations: dict[int, list[int]],
) -> dict[str, PrefixPair]:
    """`{parent_pair_hash: donor PrefixPair}`, one entry per row, from the
    per-horizon derangements. Keyed only by `parent_pair_hash` -- never by
    side, and never by which channel is asking -- so the SAME donor supplies
    both a row's positive and negative member, and both the dynamics and
    property channel in the `both` arm (pre-registration §1.3).
    """
    donor_of: dict[str, PrefixPair] = {}
    for horizon, ordered in ordered_by_horizon.items():
        sigma = permutations[horizon]
        for i, h in enumerate(ordered):
            donor_of[h] = by_hash[ordered[sigma[i]]]
    return donor_of


# ---------------------------------------------------------------------------
# Model inputs and scoring. Reuses `train.FeatureCache`'s cached
# `.marginal`/`.spec_features` and `features.encode_events` exactly as
# `train._stack` does -- never a second marginal/spec-encoding
# implementation -- just parameterized over a per-example dynamics source and
# property source instead of always the example's own row.
# ---------------------------------------------------------------------------


def _stack_channels(
    cache: train.FeatureCache,
    batch: list[PrefixPair],
    side: str,
    dynamics_of: dict[str, PrefixPair],
    property_of: dict[str, PrefixPair],
) -> dict[str, torch.Tensor]:
    """Like `train._stack(cache, batch, side, "global")`, except
    `state_marginal`/`spec_transitions`/`spec_labels` are read off
    `dynamics_of[e.parent_pair_hash]` and `spec_properties`/`slot_mask` off
    `property_of[e.parent_pair_hash]`, instead of always `e` itself.
    `event_dist`/`step_mask` always come from `e`'s own trace: the trace is
    never permuted (pre-registration §1.1). Passing the identity mapping
    (`{h: by_hash[h] for h in by_hash}`) for both arguments reproduces
    `train._stack`'s `"global"` branch bit for bit -- same cache, same
    calls, same arguments -- which is what makes the `identity` arm's hard
    gate against `results/detection.csv` meaningful
    (`_check_identity_control`).
    """
    events = [e.positive if side == "positive" else e.negative for e in batch]
    length = batch[0].length
    if any(len(ev) != length for ev in events):
        raise ValidationError("_stack_channels: batch is not homogeneous in length")

    inputs: dict[str, torch.Tensor] = {
        "event_dist": torch.stack([encode_events(ev) for ev in events]),
        "step_mask": torch.ones(len(batch), length, dtype=torch.float64),
    }

    dyn_sources = [dynamics_of[e.parent_pair_hash] for e in batch]
    dyn_events = [d.positive if side == "positive" else d.negative for d in dyn_sources]
    inputs["state_marginal"] = torch.stack(
        [cache.marginal(d.spec_id, d.parent_pair_hash, side, ev, d.length) for d, ev in zip(dyn_sources, dyn_events)]
    )
    dyn_feats = [cache.spec_features(d.spec_id) for d in dyn_sources]
    inputs["spec_transitions"] = torch.stack([f.transitions for f in dyn_feats])
    inputs["spec_labels"] = torch.stack([f.labels for f in dyn_feats])

    prop_sources = [property_of[e.parent_pair_hash] for e in batch]
    prop_feats = [cache.spec_features(p.spec_id) for p in prop_sources]
    inputs["spec_properties"] = torch.stack([f.properties for f in prop_feats])
    inputs["slot_mask"] = torch.stack([f.slot_mask for f in prop_feats])
    return inputs


def _score_all_arm(
    model: EnergyModel,
    cache: train.FeatureCache,
    examples: Sequence[PrefixPair],
    dynamics_of: dict[str, PrefixPair],
    property_of: dict[str, PrefixPair],
) -> dict[str, tuple[float, float]]:
    """`{parent_pair_hash: (E_pos, E_neg)}` for every example, batched
    through `train.batches` exactly as `evaluation._score_all` batches for
    `detection.csv` -- homogeneous in length, deterministic order
    (`rng=None`). Caller must already hold `model.eval()` and
    `torch.no_grad()`.
    """
    out: dict[str, tuple[float, float]] = {}
    for batch in train.batches(list(examples), config.BATCH_SIZE, rng=None):
        pos = model(**_stack_channels(cache, batch, "positive", dynamics_of, property_of)).energy
        neg = model(**_stack_channels(cache, batch, "negative", dynamics_of, property_of)).energy
        for example, p, n in zip(batch, pos.tolist(), neg.tolist()):
            out[example.parent_pair_hash] = (p, n)
    return out


def _donor_pair_count(
    members: Sequence[PrefixPair],
    dynamics_of: dict[str, PrefixPair],
    property_of: dict[str, PrefixPair],
) -> int:
    """Distinct donor `parent_pair_hash`es actually consulted by `members`
    for either channel, excluding self-references. 0 for `identity` (no
    channel is permuted); == `len(members)` for the other three arms, since
    the derangement is a bijection (injective on any subset, including one
    cell's members) and `both` draws both of its channels from the SAME
    donor per row, so its count does not double. A cheap, measured
    per-(arm, cell) confirmation that the injectivity guarantee actually
    held in the computed mapping, not just assumed from the construction.
    """
    donors: set[str] = set()
    for m in members:
        dyn = dynamics_of[m.parent_pair_hash].parent_pair_hash
        if dyn != m.parent_pair_hash:
            donors.add(dyn)
        prop = property_of[m.parent_pair_hash].parent_pair_hash
        if prop != m.parent_pair_hash:
            donors.add(prop)
    return len(donors)


# ---------------------------------------------------------------------------
# Identity control: the hard gate against results/detection.csv.
# ---------------------------------------------------------------------------

_IDENTITY_CONTROL_FIELDS: tuple[str, ...] = ("auroc", "paired_ranking_accuracy", "mean_energy_pos", "mean_energy_neg")


def _check_identity_control(identity_rows: dict[tuple[str, str, int], dict], detection_csv_path: Path) -> dict:
    """Pre-registration §1.3's mandatory control: arm `identity`'s per-cell
    `auroc`/`paired_ranking_accuracy`/`mean_energy_pos`/`mean_energy_neg`
    must reproduce `detection_csv_path`'s global-arm rows bit for bit. Raises
    `ValidationError` naming the worst discrepancy if not; otherwise returns
    the measured `{"cells_compared", "max_abs_difference", "bit_identical"}`
    summary.
    """
    detection_rows = claims.load_detection(detection_csv_path)
    global_rows = {(r["spec_id"], r["tier"], r["checkpoint_seed"]): r for r in detection_rows if r["arm"] == "global"}

    if set(global_rows) != set(identity_rows):
        diff = set(global_rows) ^ set(identity_rows)
        raise ValidationError(
            f"_check_identity_control: key mismatch between the {len(identity_rows)} computed identity-arm "
            f"cells and the {len(global_rows)} global-arm rows in {detection_csv_path}; {len(diff)} key(s) "
            f"differ, e.g. {sorted(diff)[:5]}"
        )

    worst_diff = 0.0
    worst: tuple[tuple[str, str, int], str, float, float] | None = None
    for key, computed in identity_rows.items():
        original = global_rows[key]
        for field in _IDENTITY_CONTROL_FIELDS:
            diff = abs(computed[field] - original[field])
            if diff > worst_diff:
                worst_diff = diff
                worst = (key, field, computed[field], original[field])

    bit_identical = worst_diff == 0.0
    if not bit_identical:
        key, field, computed_value, original_value = worst  # type: ignore[misc]
        raise ValidationError(
            f"_check_identity_control: arm 'identity' does not reproduce {detection_csv_path}'s global arm "
            f"exactly. Worst discrepancy at (spec_id, tier, checkpoint_seed)={key!r}, field={field!r}: "
            f"computed={computed_value!r} vs detection.csv={original_value!r} (abs diff {worst_diff!r})"
        )

    return {"cells_compared": len(identity_rows), "max_abs_difference": worst_diff, "bit_identical": bit_identical}


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------


def run_channel_ablation(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict:
    """R-c: re-score `test_structural`'s full-length pairs under the four
    dynamics/property permutation arms (module docstring), on the three
    frozen `global` HEAD checkpoints. Writes `results_dir/channel_ablation.json`
    and `.csv`, and returns the JSON payload. Reads `results_dir/detection.csv`
    and `results_dir/training_runs.json`, and the three frozen `global`
    checkpoints under `train.DEFAULT_CHECKPOINT_DIR`; writes nothing else and
    retrains nothing.
    """
    torch.set_num_threads(config.TORCH_THREADS)
    results_dir = Path(results_dir)
    corpus = dataset.load_corpus()

    checkpoints = [
        c
        for c in evaluation._load_checkpoints(train.DEFAULT_CHECKPOINT_DIR, results_dir / "training_runs.json")
        if c.arm == "global"
    ]
    if len(checkpoints) != len(config.MODEL_SEEDS):
        raise ValidationError(f"expected {len(config.MODEL_SEEDS)} global checkpoints, got {len(checkpoints)}")
    if len({c.grid_index for c in checkpoints}) != 1:
        raise ValidationError(f"global checkpoints disagree on grid_index: {[c.grid_index for c in checkpoints]}")

    test_pairs = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    examples = [evaluation._full_length_pair(p) for p in test_pairs]
    for e in examples:
        if e.length != e.horizon:
            raise ValidationError(f"{e.parent_pair_hash}: length {e.length} != horizon {e.horizon}")

    by_hash = {e.parent_pair_hash: e for e in examples}
    ordered_by_horizon = _pair_hashes_by_horizon(examples)
    permutations = _build_permutations(ordered_by_horizon)
    for horizon, sigma in permutations.items():
        n = len(ordered_by_horizon[horizon])
        assert len(sigma) == n and sorted(sigma) == list(range(n)) and all(sigma[i] != i for i in range(n)), (
            f"_build_permutations: horizon {horizon} permutation is not a derangement"
        )
    donor_of = _donor_mapping(by_hash, ordered_by_horizon, permutations)
    identity_of = {h: by_hash[h] for h in by_hash}

    arm_sources: dict[str, tuple[dict[str, PrefixPair], dict[str, PrefixPair]]] = {
        "identity": (identity_of, identity_of),
        "dynamics": (donor_of, identity_of),
        "property": (identity_of, donor_of),
        "both": (donor_of, donor_of),
    }

    cells: dict[tuple[str, str], list[PrefixPair]] = defaultdict(list)
    for e in examples:
        cells[(e.spec_id, e.tier)].append(e)

    cache = train.FeatureCache(corpus)

    csv_rows: list[dict] = []
    per_arm: dict[str, dict] = {}
    identity_rows: dict[tuple[str, str, int], dict] = {}
    identity_control: dict = {}

    for arm in ARMS:
        dyn_of, prop_of = arm_sources[arm]
        donor_pair_count_by_cell = {
            cell: _donor_pair_count(members, dyn_of, prop_of) for cell, members in cells.items()
        }

        per_seed_macro: dict[int, float] = {}
        for ckpt in checkpoints:
            model = ckpt.build_model()
            model.eval()
            with torch.no_grad():
                energies_by_hash = _score_all_arm(model, cache, examples, dyn_of, prop_of)

            arm_seed_rows: list[dict] = []
            for cell, members in cells.items():
                spec_id, tier = cell
                pos_e = [energies_by_hash[m.parent_pair_hash][0] for m in members]
                neg_e = [energies_by_hash[m.parent_pair_hash][1] for m in members]
                row = {
                    "arm": arm,
                    "spec_id": spec_id,
                    "tier": tier,
                    "checkpoint_seed": ckpt.model_seed,
                    "fsm_hash": members[0].fsm_hash,
                    "donor_pair_count": donor_pair_count_by_cell[cell],
                    "n_pairs": len(members),
                    "auroc": evaluation._auroc(pos_e, neg_e),
                    "mean_energy_pos": sum(pos_e) / len(pos_e),
                    "mean_energy_neg": sum(neg_e) / len(neg_e),
                }
                csv_rows.append(row)
                arm_seed_rows.append(row)
                if arm == "identity":
                    identity_rows[(spec_id, tier, ckpt.model_seed)] = {
                        "auroc": row["auroc"],
                        "paired_ranking_accuracy": evaluation._paired_ranking_accuracy(pos_e, neg_e),
                        "mean_energy_pos": row["mean_energy_pos"],
                        "mean_energy_neg": row["mean_energy_neg"],
                    }

            per_seed_macro[ckpt.model_seed] = evaluation._fsm_macro_auroc(corpus, arm_seed_rows)

        median = statistics.median(per_seed_macro[s] for s in config.MODEL_SEEDS)
        per_arm[arm] = {
            "per_seed_macro_auroc": {str(s): v for s, v in per_seed_macro.items()},
            "median_macro_auroc": median,
            "verdict": _classify_arm(median),
        }

        if arm == "identity":
            # Fail fast on the mandatory hard gate (pre-registration §1.3)
            # before the other three arms' compute is spent.
            identity_control = _check_identity_control(identity_rows, results_dir / "detection.csv")

    reading, branches_matched = _classify_reading({arm: per_arm[arm]["verdict"] for arm in ARMS})

    payload = {
        "permutation_by_horizon": {str(h): sigma for h, sigma in permutations.items()},
        "derangement_verified": True,
        "identity_control": identity_control,
        "per_arm": per_arm,
        "reading": reading,
        "reading_text": OUTCOME_TEXT[reading],
        "reading_branches_matched": branches_matched,
        "bands": {"survives_at": SURVIVES_AT, "collapses_at": COLLAPSES_AT},
        "provenance": {
            "git_commit": train._git("rev-parse", "HEAD"),
            "config_hash": config.FrozenConfig().config_hash(),
            "corpus_manifest_commit": corpus.manifest["git_commit"],
            "checkpoint_sha256": {str(c.model_seed): c.sha256 for c in checkpoints},
            "checkpoint_grid_index": checkpoints[0].grid_index,
            "eval_seed": config.EVAL_SEED,
            "rng_stream_label": RNG_STREAM_LABEL,
            "prereg": "docs/attribution-prereg.md",
        },
    }

    csv_rows.sort(key=lambda r: (r["arm"], r["spec_id"], r["tier"], r["checkpoint_seed"]))
    evaluation._write_csv(results_dir / "channel_ablation.csv", csv_rows, CHANNEL_ABLATION_CSV_COLUMNS)
    evaluation._write_json(results_dir / "channel_ablation.json", payload)
    return payload

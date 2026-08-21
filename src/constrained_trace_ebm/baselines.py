"""Rock 4 result registries: `results/baselines.csv` (C3) and
`results/localisation.csv` (C2) -- PROTOCOL.md §4.3, §4.4, §7;
docs/rock4-registry-schemas.md is the frozen schema and wins on any conflict
with this docstring.

**Reuse, not reimplementation.** Checkpoint loading, the four provenance
guards, full-length pair construction, batched energy scoring and the
CSV/JSON writers are all `evaluation.py`'s (imported and called as
`evaluation._foo`, the same cross-module private-reuse convention
`ablation.py`/`channel_ablation.py` already use for `_load_checkpoints`).
This module adds only what is specific to the two Rock 4 registries: the
per-instance (not per-cell) row shape, the C2-eligible population
(`localisation.is_c2_eligible` via `localisation.witness_example`), and the
position-only baseline (`localisation.fit_position_only`).

**`binary_classifier` does not exist yet.** `BASELINE_ARMS` declares it (the
schema requires all three arms in every `baselines.csv` cell); today
`evaluation._load_checkpoints` refuses cleanly -- naming the missing
`training_runs.json` entry -- because no checkpoint has been trained for it.
That is the documented, intended behaviour (PLAN.md Rock 4's proof line
names `binary_classifier` as one of the three declared arms), not a gap this
module routes around. `results/localisation.csv` does not depend on it at
all (its own arms are `global`/`position_only`) and is produced whether or
not the classifier exists -- see `run_baselines`'s docstring for the one
scope decision this implies.

**Decisions this module makes that the frozen docs leave open**, recorded
here rather than silently guessed at (also repeated at each call site):

1. `instance_id` is `f"{pair_hash}:pos"` / `f"{pair_hash}:neg"` -- no field
   for it exists anywhere on-disk. This mirrors how `detection.csv` already
   scores the *same* positive trace once per tier-pair it belongs to (never
   collapsing to one row per unique trace content), so per-(pair, member) is
   the reading consistent with the existing registry, not a new convention.
2. `dataset_manifest_hash` is `sha256(canonical_json(corpus.manifest))` --
   the manifest carries per-file hashes (`materialized_file_hashes`) but no
   single combined digest of itself.
3. `event_ids` are the trace's own event-name strings (`Trace.events`'
   native representation everywhere else in this project), not integers.
   `state_ids` are the `len(events)` **post-transition** FSM states
   (`fsm.derive_states(...)[1:]`), matching `oracle.py`'s own convention that
   a violation witnessed entering state `i` is attributed to step `i - 1`.
   `proposition_signals[t]` is `sorted(fsm.labels[state_ids[t]])`.
4. `property_order_variant_id` records a static, purely descriptive label --
   property-list reversal of `len(pair.spec.properties)`, empty for a
   <2-property spec -- and wave 4.4 leaves its formula untouched (existing,
   pinned tests check its exact string). The actual §4.4 rescore added this
   wave (`_property_order_permutation`/`_score_permuted`, below) is a
   *separate* mechanism and does not need to number-match it: a cyclic
   rotation of all `config.PROPERTY_SLOTS` rows of
   `features.SpecFeatures.properties` -- padding included, never just the
   real slots -- keyed by a stable hash of `instance_id` (never Python's
   own `hash()`, which is randomised per process and would not reproduce
   run to run). Spanning the padded rows is not decoration:
   `localisation.predict_witness`'s own docstring already explains why an
   ungated padded slot emits a nonzero, `t`-varying term, so a permutation
   confined to the real slots alone could never move one into a
   masked-as-real position and could never exercise the one failure mode
   this wave was warned about -- `spec_properties` and `slot_mask` must
   move by the exact same index map, or the rescore silently activates an
   empty slot (see `_score_permuted`'s docstring, and
   `tests/test_baselines.py`'s coherence test, which builds the broken
   variant by hand to prove the mask has to follow). Flagged for the
   supervisor: `property_order_variant_id` and the permutation actually
   applied are independent designs that happen to sit in adjacent columns.
6. **The near-zero delta this diagnostic reports is a structural property of
   `model.py`, not a trained one.** `EnergyModel.forward` embeds each
   property slot independently (`self.slot_embed`, one `nn.Linear` shared
   and broadcast across `p`, no positional term over the slot axis at all)
   and pools with a plain sum over `p`; summation does not care about the
   order of its terms, so for the `global` arm, a *consistent* slot
   permutation leaves every `e_{t,p}`'s contribution to `e_t` unchanged as
   a set, only reordered -- `energy_total_permuted` is provably equal to
   `energy_total` (up to float summation-order noise) for *any* such
   permutation, regardless of what the checkpoint learned. That does not
   make the check pointless: it is still computed and recorded per
   PLAN.md's "diagnostic only ... gates no claim", now as an empirical
   confirmation of an architectural invariant rather than an assumption of
   one -- and the coherence failure mode in decision 4 above is real
   exactly because it breaks the "consistent" precondition this proof
   depends on.
7. `ctebm eval --baselines` gates both registries on ONE checkpoint load
   requiring all of `BASELINE_ARMS`, mirroring `evaluation.run_evaluation`'s
   existing detection+intervention coupling exactly (and the single shared
   "Proof:" line in PLAN.md naming both files together). This means
   `results/localisation.csv` -- which does not need `binary_classifier` --
   is *today* blocked by its absence too. The alternative (load `global`
   alone for localisation, independently of the baselines-arms load) is
   equally defensible and was not chosen only for consistency with the
   existing coupled precedent; flagged for the supervisor to override.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from constrained_trace_ebm import config, dataset, evaluation, localisation, train
from constrained_trace_ebm.dataset import FrozenCorpus, PairRecord
from constrained_trace_ebm.evaluation import _Checkpoint
from constrained_trace_ebm.features import (
    encode_events,
    encode_spec,
    hard_state_marginal,
)
from constrained_trace_ebm.fsm import Spec, Trace, derive_states
from constrained_trace_ebm.localisation import PositionOnlyTable, WitnessExample
from constrained_trace_ebm.model import EnergyModel
from constrained_trace_ebm.oracle import violated_property_ids
from constrained_trace_ebm.validate import ValidationError

DEFAULT_RESULTS_DIR = evaluation.DEFAULT_RESULTS_DIR

# docs/rock4-registry-schemas.md §0: one artefact, one name -- no `_energy` suffix.
BASELINE_ARMS: tuple[str, ...] = ("global", "local_window", "binary_classifier")
LOCALISATION_ARMS: tuple[str, ...] = ("global", "position_only")

# docs/rock4-registry-schemas.md §1/§2: columns, in order. Frozen -- do not reorder.
BASELINE_COLUMNS: tuple[str, ...] = (
    "instance_id", "arm", "checkpoint_seed", "fsm_hash", "near_cluster_id", "spec_id", "tier", "horizon",
    "split", "regime", "label_valid", "score_kind", "score_valid", "model_hash", "parameter_count",
    "config_hash", "dataset_manifest_hash", "run_config_hash",
)
LOCALISATION_COLUMNS: tuple[str, ...] = (
    "instance_id", "arm", "checkpoint_seed", "fsm_hash", "near_cluster_id", "spec_id", "tier", "horizon",
    "split", "regime", "single_violation_slot_count", "violation_index", "predicted_witness", "exact_step",
    "within_pm1", "property_order_variant_id",
    "energy_total", "energy_total_permuted", "energy_delta_permuted", "predicted_witness_permuted",
    "witness_agreement",
    "event_ids", "state_ids", "proposition_signals", "step_mask",
    "energy_by_step", "model_hash", "baseline_table_hash", "dataset_manifest_hash", "run_config_hash",
)

_BASELINE_KEY_FIELDS: tuple[str, ...] = ("instance_id", "arm", "checkpoint_seed")
_LOCALISATION_KEY_FIELDS: tuple[str, ...] = ("instance_id", "arm", "checkpoint_seed")

# docs/rock4-registry-schemas.md §2: "higher always means more valid".
_SCORE_KIND_BY_ARM: dict[str, str] = {"global": "energy", "local_window": "energy", "binary_classifier": "logit"}


# ---------------------------------------------------------------------------
# Small shared helpers: hashing, instance ids, the per-step energy array,
# the order-diagnostic id.
# ---------------------------------------------------------------------------


def _hash_payload(payload: dict) -> str:
    """Same recipe as `config.FrozenConfig.config_hash` /
    `localisation.PositionOnlyTable.table_hash`: canonical JSON, sha256."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _dataset_manifest_hash(corpus: FrozenCorpus) -> str:
    """A single content hash of the whole frozen manifest. See module
    docstring decision 2: no such field exists on `corpus.manifest` itself."""
    return _hash_payload(corpus.manifest)


def _instance_id(pair_hash: str, member: str) -> str:
    """See module docstring decision 1. `member` is `"pos"` or `"neg"`."""
    return f"{pair_hash}:{member}"


def _step_energy_array(step_property_energy: torch.Tensor, slot_mask: torch.Tensor | None) -> torch.Tensor:
    """The same `e_t = sum_p e_{t,p}` gate `localisation.predict_witness`
    applies internally before its argmax scan, exposed here as the full
    per-step `[T]` array for `energy_by_step` (`predict_witness` itself only
    returns the argmax index, never the array it scanned)."""
    if step_property_energy.ndim == 2:
        gated = step_property_energy * slot_mask.to(step_property_energy.dtype)
        return gated.sum(dim=-1)
    return step_property_energy


def _property_order_variant_id(n_properties: int) -> str:
    """See module docstring decision 4. Reversal is the simplest non-identity
    permutation; a spec with fewer than 2 properties has none."""
    if n_properties < 2:
        return ""
    permuted = tuple(reversed(range(n_properties)))
    return "reverse:" + "-".join(str(i) for i in permuted)


def _property_order_permutation(instance_id: str) -> tuple[int, ...]:
    """See module docstring decision 4. A deterministic, non-identity
    permutation of *all* `config.PROPERTY_SLOTS` rows of
    `features.SpecFeatures.properties` (real content and padding alike),
    derived from `instance_id` via a stable hash -- `hashlib.sha256`, the
    same primitive `_hash_payload` already uses, never Python's built-in
    `hash()`, which is randomised per process (`PYTHONHASHSEED`) and would
    not reproduce run to run.

    Implemented as a cyclic rotation by `k` slots, `k` drawn from the hash
    into `1 .. PROPERTY_SLOTS - 1`: rotating by a nonzero `k` modulo
    `PROPERTY_SLOTS` can never equal the identity, for any `PROPERTY_SLOTS
    >= 2` -- non-identity by construction, not by a post-hoc check.

    Spans the whole slot axis, padding included, on purpose: see
    `_score_permuted`'s docstring for why a permutation confined to only the
    real (`slot_mask == 1`) slots could never expose the padding-coherence
    failure this wave was warned about. `config.PROPERTY_SLOTS` is a
    corpus-wide constant (currently 3, `config.py`) -- every spec this
    project's `validate_spec` accepts has at least `P_MIN = 1` real slot
    (`fsm.py`), but `PROPERTY_SLOTS` itself, not the real-slot count of any
    one instance, is what has to be `>= 2` for this function to be defined,
    and it always is. The guard below is defensive, not a case this
    codebase's data (corpus or test fixtures) ever reaches.
    """
    n = config.PROPERTY_SLOTS
    if n < 2:
        raise ValidationError(
            f"_property_order_permutation: config.PROPERTY_SLOTS={n} admits no non-identity permutation"
        )
    digest = hashlib.sha256(f"property_order_permutation:{instance_id}".encode()).hexdigest()
    k = 1 + (int(digest, 16) % (n - 1))
    return tuple((i + k) % n for i in range(n))


def _score_permuted(
    model: EnergyModel, spec: Spec, events: tuple[str, ...], instance_id: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rescore `(spec, events)` under `_property_order_permutation(instance_id)`,
    through the same forward path `evaluation._score_trace_under_spec` uses
    for the declared pass -- same `encode_events`/`hard_state_marginal`/
    `encode_spec`, same `model(...)` call. Reimplemented here rather than
    routed through that function, which has no hook to accept
    already-permuted spec features: it always derives them fresh from
    `spec` via `encode_spec`, which re-sorts `spec.properties` by `.id()`
    (`features.py`) regardless of the tuple's own order -- permuting the
    `Spec` object itself before calling it would be silently undone. A
    permutation has to act on the *encoded* `SpecFeatures` tensors, after
    `encode_spec`, never on the `Spec` before it.

    `spec_properties` and `slot_mask` are permuted by the exact same index
    map (`index_select` on dim 0) -- moving one without the other would
    silently activate a padded slot or silence a real one, the "un `e_t`
    non gaté n'est pas une décomposition de l'énergie du modèle" failure
    `localisation.predict_witness`'s own docstring already warns about.
    `spec_transitions`/`spec_labels` (dynamics, not properties) and
    `event_dist`/`state_marginal` (the trace) are untouched: this
    permutes presentation of the property list only, never the spec's
    dynamics or the trace being scored.

    Returns `(step_property_energy [T, P], slot_mask [P], energy [scalar])`
    -- the permuted-pass counterparts of the three things the declared pass
    already reads off `evaluation._score_trace_under_spec`'s `EnergyOutput`
    and `encode_spec`'s `SpecFeatures.slot_mask`, so a caller can feed them
    to `localisation.predict_witness`/`_step_energy_array` exactly as it
    does for the declared pass.

    Scoped to arms that use spec/state features, like `_score_trace_under_spec`'s
    own non-`event_only` branch -- unlike that function, this has no
    `event_only` branch at all, because `_run_localisation` (this module's
    only caller) only ever scores the `global` arm.
    """
    feats = encode_spec(spec)
    perm = torch.tensor(_property_order_permutation(instance_id), dtype=torch.long)
    permuted_properties = feats.properties.index_select(0, perm)
    permuted_slot_mask = feats.slot_mask.index_select(0, perm)

    event_dist = encode_events(events).unsqueeze(0)
    step_mask = torch.ones(1, len(events), dtype=torch.float64)
    marginal = hard_state_marginal(spec.fsm, events).unsqueeze(0)
    output = model(
        event_dist=event_dist,
        step_mask=step_mask,
        state_marginal=marginal,
        spec_transitions=feats.transitions.unsqueeze(0),
        spec_labels=feats.labels.unsqueeze(0),
        spec_properties=permuted_properties.unsqueeze(0),
        slot_mask=permuted_slot_mask.unsqueeze(0),
    )
    return output.step_property_energy.squeeze(0), permuted_slot_mask, output.energy.squeeze(0)


# ---------------------------------------------------------------------------
# The position-only baseline: fit on train only (R9), a hard, re-checked stop.
# ---------------------------------------------------------------------------


def _fit_position_only_table(train_pairs: Sequence[PairRecord]) -> PositionOnlyTable:
    """PROTOCOL.md §4.4 / docs/rock4-registry-schemas.md: fitted on **train
    only**. `localisation.fit_position_only` cannot enforce this itself
    (`WitnessExample` carries no split field -- that module's own design,
    see its docstring); this is the caller-side R9 guard, and it is a hard
    stop, not a comment: every `pair.split` is re-verified here, never
    assumed from wherever the caller sourced `train_pairs`.
    """
    leaked = [p.pair_hash for p in train_pairs if p.split != "train"]
    if leaked:
        raise ValidationError(
            f"_fit_position_only_table: {len(leaked)} non-train pair(s) would leak into position_only "
            f"fitting (R9): {leaked[:5]}"
        )
    examples: list[WitnessExample] = []
    for pair in train_pairs:
        example = localisation.witness_example(pair.spec, Trace(events=pair.negative), horizon=pair.horizon)
        if example is not None:
            examples.append(example)
    return localisation.fit_position_only(examples)


# ---------------------------------------------------------------------------
# Expected-key enumerators (guard 6, anti-join -- built before any scoring).
# ---------------------------------------------------------------------------


def _expected_baseline_keys(
    eligible_pairs: Sequence[PairRecord], arms: tuple[str, ...] = BASELINE_ARMS
) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    for pair in eligible_pairs:
        for member in ("pos", "neg"):
            instance_id = _instance_id(pair.pair_hash, member)
            for arm in arms:
                for seed in config.MODEL_SEEDS:
                    keys.add((instance_id, arm, seed))
    return keys


def _expected_localisation_keys(
    eligible: Sequence[tuple[PairRecord, WitnessExample]], arms: tuple[str, ...] = LOCALISATION_ARMS
) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    for pair, _example in eligible:
        instance_id = _instance_id(pair.pair_hash, "neg")
        for arm in arms:
            for seed in config.MODEL_SEEDS:
                keys.add((instance_id, arm, seed))
    return keys


# ---------------------------------------------------------------------------
# Registry-specific guards, beyond what evaluation.py already provides.
# ---------------------------------------------------------------------------


def _assert_uniform_field(rows: Sequence[dict], field: str) -> None:
    """Every row of ONE registry's own output shares one run -- shares one
    `dataset_manifest_hash` and one `run_config_hash` by construction. Reused
    for both fields on both registries."""
    values = {row[field] for row in rows}
    if len(values) > 1:
        raise ValidationError(f"{field!r} is not uniform across the registry's own rows: {sorted(values)[:5]}")


def _assert_localisation_population(rows: Sequence[dict]) -> None:
    """PROTOCOL.md §4.4 population: T1 excluded by tier, multi-slot excluded
    by count. Redundant with `localisation.is_c2_eligible`'s own filtering at
    population-build time (module docstring) -- kept anyway, the same
    "complete checklist" style `evaluation._audit_registry`'s `dynamics_ok`
    check already uses, so a future refactor that widens the population by
    accident is still caught here."""
    bad_tier = [r["instance_id"] for r in rows if r["tier"] not in ("t2", "t3")]
    if bad_tier:
        raise ValidationError(f"localisation registry: {len(bad_tier)} row(s) outside {{t2,t3}} tiers: {bad_tier[:5]}")
    multi = [r["instance_id"] for r in rows if r["single_violation_slot_count"] != 1]
    if multi:
        raise ValidationError(f"localisation registry: {len(multi)} multi-slot row(s): {multi[:5]}")


def _assert_witness_on_unmasked_step(rows: Sequence[dict]) -> None:
    """`localisation.predict_witness` cannot itself return a masked step (it
    only scans unmasked positions) -- this re-verifies the invariant at the
    registry-row level anyway, the same defensive redundancy this codebase
    already applies elsewhere (e.g. `evaluation._audit_registry`'s (v))."""
    for row in rows:
        if row["arm"] == "position_only":
            continue  # no trace access, no step_mask -- docs/rock4-registry-schemas.md §1
        mask = json.loads(row["step_mask"])
        witness = row["predicted_witness"]
        if not (0 <= witness < len(mask)) or mask[witness] != 1.0:
            raise ValidationError(
                f"localisation registry: instance_id={row['instance_id']!r} predicted_witness={witness} "
                f"is not an unmasked step of step_mask={mask}"
            )


def _assert_energy_by_step_finite(rows: Sequence[dict]) -> None:
    """`evaluation._assert_no_nan_inf` only checks plain scalar row fields;
    `energy_by_step` is a JSON-encoded array column, so it needs its own
    finiteness check."""
    for row in rows:
        for value in json.loads(row["energy_by_step"]):
            if not math.isfinite(value):
                raise ValidationError(
                    f"localisation registry: non-finite energy_by_step entry in row "
                    f"{row['instance_id']!r}: {value!r}"
                )


def _assert_position_only_identical_across_seeds(rows: Sequence[dict]) -> None:
    """docs/rock4-registry-schemas.md §1 / the position_only pitfall:
    materialised at all three seeds so the key stays total, but with no real
    per-seed variation -- its three rows per instance must be identical, and
    `baseline_table_hash` identical across all of them. A difference is a
    defect, not noise."""
    position_only = [r for r in rows if r["arm"] == "position_only"]
    hashes = {r["baseline_table_hash"] for r in position_only}
    if len(hashes) > 1:
        raise ValidationError(f"position_only baseline_table_hash is not identical across seeds: {sorted(hashes)}")
    by_instance: dict[str, set] = {}
    for r in position_only:
        fingerprint = (r["predicted_witness"], r["exact_step"], r["within_pm1"], r["violation_index"])
        by_instance.setdefault(r["instance_id"], set()).add(fingerprint)
    inconsistent = {iid: fps for iid, fps in by_instance.items() if len(fps) > 1}
    if inconsistent:
        raise ValidationError(f"position_only predictions differ across seeds for instance(s): {list(inconsistent)[:5]}")


# ---------------------------------------------------------------------------
# results/baselines.csv (C3).
# ---------------------------------------------------------------------------


def _row_dict_for_baseline(
    *, pair: PairRecord, member: str, arm: str, seed: int, score_kind: str, score_valid: float,
    model_hash: str, parameter_count: int, config_hash: str, dataset_manifest_hash: str,
) -> dict:
    return {
        "instance_id": _instance_id(pair.pair_hash, member),
        "arm": arm,
        "checkpoint_seed": seed,
        "fsm_hash": pair.fsm_hash,
        "near_cluster_id": pair.near_cluster_id,
        "spec_id": pair.spec_id,
        "tier": pair.tier,
        "horizon": pair.horizon,
        "split": dataset.TEST_STRUCTURAL,
        "regime": "matched",
        "label_valid": member == "pos",
        "score_kind": score_kind,
        "score_valid": score_valid,
        "model_hash": model_hash,
        "parameter_count": parameter_count,
        "config_hash": config_hash,
        "dataset_manifest_hash": dataset_manifest_hash,
        "run_config_hash": "",  # stamped once run_config is built, below
    }


def _run_baselines(
    corpus: FrozenCorpus,
    checkpoints: Sequence[_Checkpoint],
    eval_fsm_hashes: set[str],
    eval_near_cluster_ids: set[int],
    out_csv: Path,
    out_run_config: Path,
    *,
    arms: tuple[str, ...] = BASELINE_ARMS,
) -> dict:
    """`checkpoints` is scored as given -- `arms` (default `BASELINE_ARMS`)
    only decides what the anti-join *expects*, so a caller testing this
    function directly can pass a smaller `checkpoints`/`arms` pair (no real
    `binary_classifier` model exists to build a working checkpoint for, see
    module docstring); `run_baselines` (below), the production entry point,
    never overrides it and so always requires the full declared set."""
    test_pairs = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    full_examples = [evaluation._full_length_pair(p) for p in test_pairs]
    by_hash = {p.pair_hash: p for p in test_pairs}
    dataset_manifest_hash = _dataset_manifest_hash(corpus)

    expected = _expected_baseline_keys(test_pairs, arms=arms)

    cache = train.FeatureCache(corpus)
    rows: list[dict] = []
    for ckpt in checkpoints:
        model = ckpt.build_model()
        model.eval()
        with torch.no_grad():
            energies_by_hash = evaluation._score_all(model, cache, full_examples, ckpt.arm)
        parameter_count = model.num_parameters()
        score_kind = _SCORE_KIND_BY_ARM[ckpt.arm]
        for pair_hash, (e_pos, e_neg) in energies_by_hash.items():
            pair = by_hash[pair_hash]
            for member, energy in (("pos", e_pos), ("neg", e_neg)):
                # `-energy` for EVERY arm, the classifier included. `_score_all`
                # goes through `train.energies`, which already puts every arm on
                # the shared "higher = more violating" scale -- for the
                # classifier that means it has ALREADY returned
                # `classifier_energy_equivalent(logit_valid) == -logit_valid`.
                # Passing that through unnegated would have written
                # `score_valid = -logit_valid`, the exact inverse of the
                # schema's "higher always means more valid", silently reporting
                # a 0.94 AUROC as 0.06. `score_kind` records which head the
                # number came from; it does not select a transformation.
                score_valid = -energy
                rows.append(
                    _row_dict_for_baseline(
                        pair=pair, member=member, arm=ckpt.arm, seed=ckpt.model_seed, score_kind=score_kind,
                        score_valid=score_valid, model_hash=ckpt.sha256, parameter_count=parameter_count,
                        config_hash=ckpt.config_hash, dataset_manifest_hash=dataset_manifest_hash,
                    )
                )

    evaluation._assert_expected_vs_observed(expected, rows, _BASELINE_KEY_FIELDS)
    evaluation._assert_no_nan_inf(rows, ("score_valid",))
    _assert_uniform_field(rows, "dataset_manifest_hash")

    run_config = evaluation._base_run_config(
        corpus, checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        declared_arms=list(arms), regime_filter="matched",
        expected_rows=len(expected), observed_rows=len(rows),
    )
    run_config["dataset_manifest_hash"] = dataset_manifest_hash
    run_config_hash = _hash_payload(run_config)
    run_config["run_config_hash"] = run_config_hash
    for row in rows:
        row["run_config_hash"] = run_config_hash
    _assert_uniform_field(rows, "run_config_hash")

    rows.sort(key=lambda r: (r["instance_id"], r["arm"], r["checkpoint_seed"]))
    evaluation._write_csv(out_csv, rows, BASELINE_COLUMNS)
    evaluation._write_json(out_run_config, run_config)

    return {"rows": len(rows), "expected_rows": len(expected)}


# ---------------------------------------------------------------------------
# results/localisation.csv (C2).
# ---------------------------------------------------------------------------


def _order_diagnostic(
    *, model, pair, feats, grid, step_mask_t, declared_witness: int, declared_energy: float
) -> dict:
    """The §4.4 property-order check, computed once per instance for the
    `global` arm. Descriptive only: `PLAN.md` Rock 4 makes it carry no
    threshold and gate no claim, so nothing here raises on the value it
    finds -- only a malformed shape would.

    The permuted witness is read with `localisation.predict_witness` under
    the **permuted** `slot_mask`, not the declared one: the whole point is
    that the two tensors move by the same index map, and reading the
    permuted grid through the declared mask is exactly the incoherence this
    diagnostic exists to be able to detect.
    """
    permuted_grid, permuted_slot_mask, permuted_energy = _score_permuted(
        model, pair.spec, pair.negative, _instance_id(pair.pair_hash, "neg")
    )
    permuted_witness = localisation.predict_witness(permuted_grid, step_mask_t, permuted_slot_mask)
    permuted_total = float(permuted_energy.item())
    return {
        "energy_total": declared_energy,
        "energy_total_permuted": permuted_total,
        "energy_delta_permuted": permuted_total - declared_energy,
        "predicted_witness_permuted": permuted_witness,
        "witness_agreement": permuted_witness == declared_witness,
    }


def _row_dict_for_localisation(
    *, pair: PairRecord, example: WitnessExample, arm: str, seed: int, predicted: int, slot_count: int,
    model_hash: str, baseline_table_hash: str, dataset_manifest_hash: str,
    event_ids: list, state_ids: list, proposition_signals: list, step_mask: list, energy_by_step: list,
    energy_total: object = "", energy_total_permuted: object = "",
    energy_delta_permuted: object = "", predicted_witness_permuted: object = "",
    witness_agreement: object = "",
) -> dict:
    sc = localisation.score(predicted, example.witness)
    return {
        "instance_id": _instance_id(pair.pair_hash, "neg"),
        "arm": arm,
        "checkpoint_seed": seed,
        "fsm_hash": pair.fsm_hash,
        "near_cluster_id": pair.near_cluster_id,
        "spec_id": pair.spec_id,
        "tier": example.tier,
        "horizon": example.horizon,
        "split": dataset.TEST_STRUCTURAL,
        "regime": "matched",
        "single_violation_slot_count": slot_count,
        "violation_index": example.witness,
        "predicted_witness": predicted,
        "exact_step": sc.exact_step,
        "within_pm1": sc.within_pm1,
        "property_order_variant_id": _property_order_variant_id(len(pair.spec.properties)),
        # PLAN.md Rock 4: the property-order invariance check is "reported as a
        # diagnostic only: it carries no threshold and gates no claim". These
        # five carry it, in the same row -- the diagnostic adds no row and the
        # key stays total. Empty for `position_only`, which has no model to
        # rescore. What they record is an ARCHITECTURAL invariant, measured
        # rather than assumed: `slot_embed` is one shared `nn.Linear` broadcast
        # over the slot axis with no positional term, and pooling over `p` is a
        # plain sum, so a *coherent* permutation (properties and slot_mask by
        # the same index map) leaves e_t unchanged -- measured at exactly 0.0.
        # An *incoherent* one moves the energy by 8.78 on the same instance,
        # which is why the two tensors must permute together.
        "energy_total": energy_total,
        "energy_total_permuted": energy_total_permuted,
        "energy_delta_permuted": energy_delta_permuted,
        "predicted_witness_permuted": predicted_witness_permuted,
        "witness_agreement": witness_agreement,
        "event_ids": json.dumps(event_ids),
        "state_ids": json.dumps(state_ids),
        "proposition_signals": json.dumps(proposition_signals),
        "step_mask": json.dumps(step_mask),
        "energy_by_step": json.dumps(energy_by_step),
        "model_hash": model_hash,
        "baseline_table_hash": baseline_table_hash,
        "dataset_manifest_hash": dataset_manifest_hash,
        "run_config_hash": "",  # stamped once run_config is built, below
    }


def _run_localisation(
    corpus: FrozenCorpus,
    global_checkpoints: Sequence[_Checkpoint],
    eval_fsm_hashes: set[str],
    eval_near_cluster_ids: set[int],
    out_csv: Path,
    out_run_config: Path,
) -> dict:
    train_pairs = corpus.pairs_for_split("train")  # never test_structural -- R9, module docstring
    table = _fit_position_only_table(train_pairs)

    test_pairs = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    eligible: list[tuple[PairRecord, WitnessExample]] = []
    for pair in test_pairs:
        example = localisation.witness_example(pair.spec, Trace(events=pair.negative), horizon=pair.horizon)
        if example is not None:
            eligible.append((pair, example))

    expected = _expected_localisation_keys(eligible)
    dataset_manifest_hash = _dataset_manifest_hash(corpus)

    rows: list[dict] = []
    for ckpt in global_checkpoints:
        model = ckpt.build_model()
        model.eval()
        with torch.no_grad():
            for pair, example in eligible:
                slot_count = len(violated_property_ids(pair.spec, Trace(events=pair.negative)))
                output = evaluation._score_trace_under_spec(model, pair.spec, pair.negative)
                feats = encode_spec(pair.spec)
                grid = output.step_property_energy.squeeze(0)
                step_mask_t = torch.ones(pair.horizon, dtype=torch.float64)
                predicted = localisation.predict_witness(grid, step_mask_t, feats.slot_mask)
                step_energy = _step_energy_array(grid, feats.slot_mask)
                states = list(derive_states(pair.spec.fsm, pair.negative)[1:])
                rows.append(
                    _row_dict_for_localisation(
                        pair=pair, example=example, arm="global", seed=ckpt.model_seed, predicted=predicted,
                        slot_count=slot_count, model_hash=ckpt.sha256, baseline_table_hash=table.table_hash,
                        dataset_manifest_hash=dataset_manifest_hash,
                        event_ids=list(pair.negative), state_ids=states,
                        proposition_signals=[sorted(pair.spec.fsm.labels.get(s, frozenset())) for s in states],
                        step_mask=[1.0] * pair.horizon,
                        energy_by_step=[float(x) for x in step_energy.tolist()],
                        **_order_diagnostic(
                            model=model, pair=pair, feats=feats, grid=grid,
                            step_mask_t=step_mask_t, declared_witness=predicted,
                            declared_energy=float(output.energy.item()),
                        ),
                    )
                )

    for seed in config.MODEL_SEEDS:
        for pair, example in eligible:
            slot_count = len(violated_property_ids(pair.spec, Trace(events=pair.negative)))
            predicted = table.predict(example.tier, example.horizon)
            rows.append(
                _row_dict_for_localisation(
                    pair=pair, example=example, arm="position_only", seed=seed, predicted=predicted,
                    slot_count=slot_count, model_hash="", baseline_table_hash=table.table_hash,
                    dataset_manifest_hash=dataset_manifest_hash,
                    event_ids=[], state_ids=[], proposition_signals=[], step_mask=[], energy_by_step=[],
                )
            )

    evaluation._assert_expected_vs_observed(expected, rows, _LOCALISATION_KEY_FIELDS)
    _assert_localisation_population(rows)
    _assert_witness_on_unmasked_step(rows)
    _assert_energy_by_step_finite(rows)
    _assert_position_only_identical_across_seeds(rows)
    _assert_uniform_field(rows, "dataset_manifest_hash")

    run_config = evaluation._base_run_config(
        corpus, global_checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        declared_arms=list(LOCALISATION_ARMS), regime_filter="matched",
        expected_rows=len(expected), observed_rows=len(rows),
    )
    run_config["dataset_manifest_hash"] = dataset_manifest_hash
    run_config["baseline_table_hash"] = table.table_hash
    run_config["n_c2_eligible_instances"] = len(eligible)
    run_config_hash = _hash_payload(run_config)
    run_config["run_config_hash"] = run_config_hash
    for row in rows:
        row["run_config_hash"] = run_config_hash
    _assert_uniform_field(rows, "run_config_hash")

    rows.sort(key=lambda r: (r["instance_id"], r["arm"], r["checkpoint_seed"]))
    evaluation._write_csv(out_csv, rows, LOCALISATION_COLUMNS)
    evaluation._write_json(out_run_config, run_config)

    return {
        "rows": len(rows), "expected_rows": len(expected),
        "n_c2_eligible_instances": len(eligible), "baseline_table_hash": table.table_hash,
    }


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------


def run_baselines(
    corpus: FrozenCorpus | None = None,
    *,
    checkpoint_dir: Path = train.DEFAULT_CHECKPOINT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    frozen: config.FrozenConfig | None = None,
) -> dict:
    """`ctebm eval --baselines`: write `results/baselines.csv` (C3) and
    `results/localisation.csv` (C2) from the frozen checkpoints and manifest
    only -- no recalibration. Every guard runs before either file is
    written; a failing guard leaves no (or no updated) CSV on disk, exactly
    like `evaluation.run_evaluation`.

    Requires checkpoints for all of `BASELINE_ARMS` -- including
    `binary_classifier`, which is not trained yet (module docstring) -- so
    this call fails today, cleanly, naming the missing `training_runs.json`
    entry, and produces neither file. That is the documented, intended
    behaviour: see module docstring decision 5 for why `localisation.csv`
    (which does not need that arm) is coupled into the same failure rather
    than produced independently.
    """
    torch.set_num_threads(config.TORCH_THREADS)
    checkpoint_dir = Path(checkpoint_dir)
    results_dir = Path(results_dir)
    corpus = corpus if corpus is not None else dataset.load_corpus()
    runs_path = results_dir / "training_runs.json"

    checkpoints = evaluation._load_checkpoints(checkpoint_dir, runs_path, arms=BASELINE_ARMS)
    evaluation._guard_stale_checkpoints(checkpoints, frozen.config_hash() if frozen is not None else None)
    evaluation._guard_artifact_hashes(checkpoints, corpus)
    evaluation._guard_commit_consistency(checkpoints)

    eval_fsm_hashes = {r.fsm_hash for r in corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)}
    eval_near_cluster_ids = evaluation._near_cluster_ids_of(corpus, eval_fsm_hashes)
    evaluation._guard_split_mismatch(checkpoints, eval_fsm_hashes)
    evaluation._guard_proximity_leak(corpus, checkpoints, eval_near_cluster_ids)

    baselines_summary = _run_baselines(
        corpus, checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        results_dir / "baselines.csv", results_dir / "baselines.run_config.json",
    )
    global_checkpoints = [c for c in checkpoints if c.arm == "global"]
    localisation_summary = _run_localisation(
        corpus, global_checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        results_dir / "localisation.csv", results_dir / "localisation.run_config.json",
    )

    return {"baselines": baselines_summary, "localisation": localisation_summary, "guards_passed": True}

"""L3 evaluation: score the frozen HEAD checkpoints against `test_structural`
(Rock 3, PROTOCOL.md §3, §4.1, §4.2, §7).

**One split, one name.** The corpus's own frozen label on a pair or root is
`"test_structural"` (`dataset.TEST_STRUCTURAL`); PROTOCOL.md §3 calls the same
thing "the structurally-unseen split". This module never invents a second
name for it -- every place below that says `split` writes the corpus's own
label, so a reader never has to check that two names mean one thing.

**Full length, not prefixes.** `pairs.prefixes` truncates a corpus pair into
many `PrefixPair`s as a *training-set augmentation* (R3.2c); §7's registry key
(`spec x tier x split x regime x arm x checkpoint_seed`) carries no length
axis at all. This module therefore builds exactly one full-length
`PrefixPair` per corpus `PairRecord` -- `length = len(pair.positive)`, the
whole trace -- and re-verifies both members with a fresh `oracle.check` rather
than trusting any label the corpus already carries (the same paranoia
`pairs.py` applies to its own truncations).

**Reuses the training forward path verbatim.** Scoring goes through
`train.FeatureCache`, `train.batches` and `train.energies` -- the exact
functions `train.py` uses to train -- so this module can never silently score
under a different tensor layout than the one the checkpoints were fit under.

**Two registries, two provenance files.** `detection.csv` is the C1 table (one
row per `spec x tier x split x regime x arm x checkpoint_seed`); `intervention.csv`
is the C1-int table (one row per `intervention_root_id x checkpoint_seed`,
global arm only -- C1-int is a claim about the full model, PROTOCOL.md §4.1).
Each gets its own `<stem>.run_config.json`, named unambiguously rather than
sharing one file two callers could disagree about.

**No claim or verdict is computed here.** This module writes measured
numbers to disk and nothing else; the decision rule in PROTOCOL.md §3 (bootstrap
lower bounds, thresholds) is a separate module's job, reading these CSVs back.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from constrained_trace_ebm import config, dataset, identity, oracle, train
from constrained_trace_ebm.dataset import FrozenCorpus, PairRecord
from constrained_trace_ebm.features import (
    encode_events,
    encode_spec,
    hard_state_marginal,
)
from constrained_trace_ebm.fsm import Spec, Trace
from constrained_trace_ebm.intervention import InterventionQuadruple, audit_quadruple
from constrained_trace_ebm.model import BinaryClassifier, EnergyModel, EnergyOutput
from constrained_trace_ebm.pairs import PrefixPair
from constrained_trace_ebm.validate import ValidationError

# The three arms PROTOCOL.md §4.6 names as sharing the frozen tuning grid, and
# therefore the three §7 requires present in every detection cell. Rock 3 ran
# with the first two; Rock 4 added `local_window` once its checkpoints existed,
# never before -- `_load_checkpoints` refuses a declared arm with no entry, so
# extending this tuple ahead of training fails every `ctebm eval` outright.
#
# `binary_classifier` is deliberately NOT here and must not be added:
# `DETECTION_COLUMNS` requires `mean_energy_pos`/`mean_energy_neg`, which a
# scalar-logit head has no honest value for. It lives in `baselines.csv` only
# (docs/rock4-registry-decision.md §3).
DECLARED_ARMS: tuple[str, ...] = ("global", "event_only", "local_window")

DEFAULT_RESULTS_DIR = Path("results")

DETECTION_COLUMNS: tuple[str, ...] = (
    "spec_id", "tier", "split", "regime", "arm", "checkpoint_seed", "fsm_hash", "near_cluster_id",
    "n_pairs", "n_pos", "n_neg", "auroc", "paired_ranking_accuracy", "mean_energy_pos", "mean_energy_neg",
    "checkpoint_sha256", "config_hash", "corpus_manifest_commit",
)
INTERVENTION_COLUMNS: tuple[str, ...] = (
    "intervention_root_id", "checkpoint_seed", "arm", "fsm_hash", "horizon", "spec_a_id", "spec_b_id",
    "energy_a_x", "energy_a_y", "energy_b_x", "energy_b_y", "rank_a_ok", "rank_b_ok", "flip",
    "checkpoint_sha256", "config_hash", "corpus_manifest_commit",
)

_DETECTION_KEY_FIELDS: tuple[str, ...] = ("spec_id", "tier", "split", "regime", "arm", "checkpoint_seed")
_INTERVENTION_KEY_FIELDS: tuple[str, ...] = ("intervention_root_id", "checkpoint_seed")

_DETECTION_NUMERIC_FIELDS: tuple[str, ...] = ("auroc", "paired_ranking_accuracy", "mean_energy_pos", "mean_energy_neg")
_INTERVENTION_NUMERIC_FIELDS: tuple[str, ...] = ("energy_a_x", "energy_a_y", "energy_b_x", "energy_b_y")


# ---------------------------------------------------------------------------
# Checkpoint loading.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Checkpoint:
    """One loaded HEAD checkpoint: enough to build a scoring-ready model and
    to write this run's provenance, without re-reading the `.pt` file twice."""

    arm: str
    grid_index: int
    model_seed: int
    path: Path
    sha256: str
    config_hash: str
    corpus_manifest_commit: str
    materialized_file_hashes: dict[str, str]
    train_fsm_hashes: tuple[str, ...]
    state_dict: dict

    def build_model(self) -> EnergyModel | BinaryClassifier:
        """A fresh model of this checkpoint's own arm, with its weights loaded.
        Architecture is never passed explicitly: `EnergyModel`'s own
        `_default_architecture(arm)` reproduces exactly what `train_one` built
        (event-only's `d_ff` included), so the state dict always matches.

        `binary_classifier` is a different class, not a fourth `EnergyModel`
        arm -- it replaces the per-`(t, p)` energy head with a scalar validity
        logit -- so the dispatch lives here rather than inside `EnergyModel`,
        whose `_ARMS` deliberately rejects it."""
        model = BinaryClassifier() if self.arm == "binary_classifier" else EnergyModel(arm=self.arm)
        model.load_state_dict(self.state_dict)
        return model


def _load_checkpoints(
    checkpoint_dir: Path, runs_path: Path, arms: tuple[str, ...] = DECLARED_ARMS
) -> list[_Checkpoint]:
    """The `len(arms) x 3` seeds HEAD checkpoints (6 for the default two Rock
    3 arms, 9 for Rock 4's `baselines.BASELINE_ARMS`), selected via
    `runs_path`'s (`results/training_runs.json`) per-arm `winning_grid_index`
    -- never a hardcoded grid index, so a re-run with a different winner is
    picked up automatically. Fails loudly, naming the missing file, if any
    declared arm/seed combination is absent."""
    if not runs_path.exists():
        raise ValidationError(f"_load_checkpoints: {runs_path} does not exist -- run `ctebm train` first")
    runs = json.loads(runs_path.read_text())
    arms_available = runs.get("arms", {})

    out: list[_Checkpoint] = []
    for arm in arms:
        if arm not in arms_available:
            raise ValidationError(
                f"_load_checkpoints: {runs_path} has no entry for declared arm {arm!r}; arms present: "
                f"{sorted(arms_available)}"
            )
        grid_index = arms_available[arm]["winning_grid_index"]
        for seed in config.MODEL_SEEDS:
            path = checkpoint_dir / f"{arm}_g{grid_index}_s{seed}.pt"
            if not path.exists():
                raise ValidationError(
                    f"_load_checkpoints: expected HEAD checkpoint {path} (arm={arm!r}, "
                    f"winning_grid_index={grid_index} from {runs_path}, seed={seed}) not found"
                )
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if (payload["arm"], payload["model_seed"], payload["grid_index"]) != (arm, seed, grid_index):
                raise ValidationError(
                    f"_load_checkpoints: {path} contents (arm={payload['arm']!r}, "
                    f"model_seed={payload['model_seed']}, grid_index={payload['grid_index']}) do not match "
                    f"what its filename implies (arm={arm!r}, model_seed={seed}, grid_index={grid_index})"
                )
            out.append(
                _Checkpoint(
                    arm=arm,
                    grid_index=grid_index,
                    model_seed=seed,
                    path=path,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    config_hash=payload["config_hash"],
                    corpus_manifest_commit=payload["corpus_manifest_commit"],
                    materialized_file_hashes=payload["materialized_file_hashes"],
                    train_fsm_hashes=tuple(payload["train_fsm_hashes"]),
                    state_dict=payload["state_dict"],
                )
            )

    if len(out) != len(arms) * len(config.MODEL_SEEDS):
        raise ValidationError(
            f"_load_checkpoints: expected {len(arms) * len(config.MODEL_SEEDS)} HEAD checkpoints, "
            f"found {len(out)}"
        )
    return out


def _checkpoint_provenance(checkpoint: _Checkpoint) -> dict:
    return {
        "arm": checkpoint.arm,
        "grid_index": checkpoint.grid_index,
        "model_seed": checkpoint.model_seed,
        "path": str(checkpoint.path),
        "sha256": checkpoint.sha256,
    }


def _near_cluster_ids_of(corpus: FrozenCorpus, fsm_hashes: Sequence[str]) -> set[int]:
    """The `near_cluster_id`s of `fsm_hashes`, derived via the corpus
    manifest -- the same source `dataset.py` itself reads `near_cluster_id`
    from. Used for both the TRAIN side (PROTOCOL.md §7: deliberately never
    reads a checkpoint's own `train_near_cluster_ids` field, since every
    checkpoint trained before the `train.py` fix -- `RootRecord` has no
    `near_cluster_id`, so that field held a second copy of `fsm_hash` under
    the wrong name -- carries a value that would make the proximity-leak
    guard below pass vacuously forever) and the EVAL side (§4.7 root sets),
    which is exactly the same join and does not need a second helper."""
    return {corpus.manifest["near_cluster_assignment"][h]["near_cluster_id"] for h in fsm_hashes}


# ---------------------------------------------------------------------------
# Guards (A.5). Each raises ValidationError naming the measured numbers.
# ---------------------------------------------------------------------------


def _guard_stale_checkpoints(checkpoints: Sequence[_Checkpoint], expected: str | None = None) -> None:
    expected = expected if expected is not None else config.FrozenConfig().config_hash()
    bad = [c for c in checkpoints if c.config_hash != expected]
    if bad:
        offenders = {f"{c.arm}_s{c.model_seed}": c.config_hash for c in bad}
        raise ValidationError(
            f"stale checkpoint(s): FrozenConfig().config_hash()={expected!r}, but {offenders} disagree"
        )


def _guard_artifact_hashes(checkpoints: Sequence[_Checkpoint], corpus: FrozenCorpus) -> None:
    expected = corpus.manifest["materialized_file_hashes"]
    bad = [c for c in checkpoints if c.materialized_file_hashes != expected]
    if bad:
        raise ValidationError(
            f"artifact hash divergence: corpus manifest materialized_file_hashes={expected}, but checkpoint(s) "
            f"{[str(c.path) for c in bad]} recorded {[c.materialized_file_hashes for c in bad]}"
        )


def _guard_commit_consistency(checkpoints: Sequence[_Checkpoint]) -> None:
    commits = {c.corpus_manifest_commit for c in checkpoints}
    if len(commits) != 1:
        raise ValidationError(f"corpus_manifest_commit not identical across the six checkpoints: {sorted(commits)}")


def _guard_split_mismatch(checkpoints: Sequence[_Checkpoint], eval_fsm_hashes: set[str]) -> None:
    for c in checkpoints:
        overlap = eval_fsm_hashes & set(c.train_fsm_hashes)
        if overlap:
            raise ValidationError(
                f"split mismatch: checkpoint {c.path} trained on {len(overlap)} held-out fsm_hash(es), "
                f"e.g. {sorted(overlap)[:5]}"
            )


def _guard_proximity_leak(corpus: FrozenCorpus, checkpoints: Sequence[_Checkpoint], eval_near_cluster_ids: set[int]) -> None:
    for c in checkpoints:
        train_clusters = _near_cluster_ids_of(corpus, c.train_fsm_hashes)
        overlap = eval_near_cluster_ids & train_clusters
        if overlap:
            raise ValidationError(
                f"proximity-cluster leak: checkpoint {c.path}'s train near-cluster set intersects eval's "
                f"at near_cluster_id(s) {sorted(overlap)}"
            )


def _anti_join(expected: set[tuple], rows: Sequence[dict], key_fields: tuple[str, ...]) -> dict[str, object]:
    """Both directions of the guard-6 anti-join: keys the corpus-derived
    `expected` set is missing from `rows`, keys `rows` has that `expected`
    never declared, and keys that appear in `rows` more than once."""
    observed_keys = [tuple(row[f] for f in key_fields) for row in rows]
    counts = Counter(observed_keys)
    return {
        "missing": expected - set(counts),
        "extra": set(counts) - expected,
        "duplicates": {k: n for k, n in counts.items() if n > 1},
    }


def _assert_expected_vs_observed(expected: set[tuple], rows: Sequence[dict], key_fields: tuple[str, ...]) -> None:
    result = _anti_join(expected, rows, key_fields)
    if result["missing"] or result["extra"] or result["duplicates"]:
        raise ValidationError(
            f"expected-vs-observed anti-join failed: {len(result['missing'])} missing "
            f"(e.g. {sorted(result['missing'])[:3]}), {len(result['extra'])} unexpected "
            f"(e.g. {sorted(result['extra'])[:3]}), {len(result['duplicates'])} duplicated key(s) "
            f"(e.g. {list(result['duplicates'])[:3]})"
        )


def _assert_no_nan_inf(rows: Sequence[dict], numeric_fields: tuple[str, ...]) -> None:
    for row in rows:
        for field in numeric_fields:
            value = row[field]
            if not math.isfinite(value):
                raise ValidationError(f"non-finite value {value!r} in column {field!r} of row {row}")


def _assert_both_labels_present(rows: Sequence[dict]) -> None:
    bad = [r for r in rows if r["n_pos"] < 1 or r["n_neg"] < 1]
    if bad:
        r = bad[0]
        raise ValidationError(
            f"{len(bad)} cell(s) missing a label -- an AUROC is undefined on a mono-label stratum; e.g. "
            f"spec_id={r['spec_id']} tier={r['tier']} arm={r['arm']} seed={r['checkpoint_seed']} "
            f"n_pos={r['n_pos']} n_neg={r['n_neg']}"
        )


def _assert_min_heldout_fsms(rows: Sequence[dict]) -> dict[str, int]:
    """PROTOCOL.md §3 / `config.MIN_HELDOUT_FSMS`: >= 60 distinct fsm_hash
    must contribute to the whole `test_structural x matched` stratum and to
    each tier separately. Counted from the produced rows themselves, not
    assumed from the corpus's known shape."""
    overall = len({r["fsm_hash"] for r in rows})
    per_tier = {tier: len({r["fsm_hash"] for r in rows if r["tier"] == tier}) for tier in sorted({r["tier"] for r in rows})}
    counts = {"test_structural_matched": overall, **per_tier}
    bad = {k: v for k, v in counts.items() if v < config.MIN_HELDOUT_FSMS}
    if bad:
        raise ValidationError(f"MIN_HELDOUT_FSMS={config.MIN_HELDOUT_FSMS} violated in stratum/stratum: {bad}")
    return counts


# ---------------------------------------------------------------------------
# Full-length pairs, scoring, and the two statistics detection.csv carries.
# ---------------------------------------------------------------------------


def _full_length_pair(pair: PairRecord) -> PrefixPair:
    """The whole-trace `PrefixPair` for one corpus pair -- `length =
    len(pair.positive)`, never a training-time truncation (module
    docstring). Both members are re-checked fresh: the corpus's own stored
    labels are never inherited, matching `pairs.prefixes`'s own paranoia
    about a builder trusting its own cached verdict."""
    length = len(pair.positive)
    if length != len(pair.negative):
        raise ValidationError(
            f"_full_length_pair: pair {pair.pair_hash} has members of length {length} and {len(pair.negative)}"
        )
    pos_verdict = oracle.check(pair.spec, Trace(events=pair.positive))
    neg_verdict = oracle.check(pair.spec, Trace(events=pair.negative))
    if not pos_verdict.valid:
        raise ValidationError(
            f"_full_length_pair: pair {pair.pair_hash}'s positive member is not oracle-valid at full length "
            f"(violation_index={pos_verdict.violation_index}, violated={pos_verdict.violated!r})"
        )
    if neg_verdict.valid:
        raise ValidationError(
            f"_full_length_pair: pair {pair.pair_hash}'s negative member is oracle-valid at full length "
            "(expected invalid)"
        )
    return PrefixPair(
        parent_pair_hash=pair.pair_hash,
        spec_id=pair.spec_id,
        fsm_hash=pair.fsm_hash,
        tier=pair.tier,
        horizon=pair.horizon,
        regime=pair.regime,
        length=length,
        positive=pair.positive,
        negative=pair.negative,
        positive_violation_index=pos_verdict.violation_index,
        negative_violation_index=neg_verdict.violation_index,
    )


def _score_all(model: EnergyModel, cache: train.FeatureCache, examples: Sequence[PrefixPair], arm: str) -> dict[str, tuple[float, float]]:
    """`{parent_pair_hash: (E_pos, E_neg)}` for every example, batched
    through `train.batches`/`train.energies` exactly as training does.
    Caller must already hold `model.eval()` and `torch.no_grad()`."""
    out: dict[str, tuple[float, float]] = {}
    for batch in train.batches(list(examples), config.BATCH_SIZE, rng=None):
        pos, neg = train.energies(model, cache, batch, arm)
        for example, p, n in zip(batch, pos.tolist(), neg.tolist()):
            out[example.parent_pair_hash] = (p, n)
    return out


def _auroc(pos_energies: Sequence[float], neg_energies: Sequence[float]) -> float:
    """Mann-Whitney AUROC over the full cross product of a cell's positives
    and negatives, scoring "invalid" with the energy (higher = more
    violating, PROTOCOL.md §4.4): `(#{E_neg > E_pos} + 0.5*#{E_neg == E_pos})
    / (n_pos * n_neg)`."""
    if not pos_energies or not neg_energies:
        raise ValidationError("_auroc: empty positive or negative energy list")
    wins = 0.0
    for e_neg in neg_energies:
        for e_pos in pos_energies:
            if e_neg > e_pos:
                wins += 1.0
            elif e_neg == e_pos:
                wins += 0.5
    return wins / (len(pos_energies) * len(neg_energies))


def _paired_ranking_accuracy(pos_energies: Sequence[float], neg_energies: Sequence[float]) -> float:
    """Fraction of the cell's OWN pairs (aligned, not cross-product) with
    `E_neg > E_pos`, ties counting 0.5 -- a secondary readout, and
    deliberately not `losses.paired_ranking_accuracy`, whose ties count as
    failures (that convention is right for a training/selection signal; this
    column is a descriptive registry number and states its own tie rule)."""
    if len(pos_energies) != len(neg_energies):
        raise ValidationError("_paired_ranking_accuracy: positive/negative lists must be aligned and equal length")
    if not pos_energies:
        raise ValidationError("_paired_ranking_accuracy: empty cell")
    correct = 0.0
    for p, n in zip(pos_energies, neg_energies):
        if n > p:
            correct += 1.0
        elif n == p:
            correct += 0.5
    return correct / len(pos_energies)


def _fsm_macro_auroc(corpus: FrozenCorpus, rows: Sequence[dict]) -> float:
    """PROTOCOL.md §3's reduction, stated once: cell AUROC -> mean over a
    spec's tier cells -> mean over a root's specs -> mean over roots.
    `rows` must already be filtered to one (arm, checkpoint_seed)."""
    by_spec: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_spec[row["spec_id"]].append(row["auroc"])
    spec_auroc = {spec_id: sum(vals) / len(vals) for spec_id, vals in by_spec.items()}

    by_root: dict[str, list[float]] = defaultdict(list)
    for spec_id, auroc in spec_auroc.items():
        by_root[corpus.specs[spec_id].fsm_hash].append(auroc)
    root_auroc = {fsm_hash: sum(vals) / len(vals) for fsm_hash, vals in by_root.items()}

    return sum(root_auroc.values()) / len(root_auroc)


def _pooled_fsm_macro_auroc(
    corpus: FrozenCorpus, energies_by_hash: dict[str, tuple[float, float]], examples_by_spec: dict[str, list[PrefixPair]]
) -> float:
    """The same reduction as `_fsm_macro_auroc`, but with each spec's AUROC
    computed by pooling its positives/negatives across all its available
    tiers into ONE Mann-Whitney, instead of averaging the per-tier cell
    AUROCs. A robustness reading of the same estimand: §7's registry key
    forces one row per `(spec, tier)`, so the per-tier-then-average number is
    the one `detection.csv` can express on its own; this pooled number is
    published beside it (in the run_config, not the CSV) so the verdict does
    not rest on which of the two equally-defensible readings is used."""
    spec_auroc: dict[str, float] = {}
    for spec_id, members in examples_by_spec.items():
        pos_e = [energies_by_hash[m.parent_pair_hash][0] for m in members]
        neg_e = [energies_by_hash[m.parent_pair_hash][1] for m in members]
        spec_auroc[spec_id] = _auroc(pos_e, neg_e)

    by_root: dict[str, list[float]] = defaultdict(list)
    for spec_id, auroc in spec_auroc.items():
        by_root[corpus.specs[spec_id].fsm_hash].append(auroc)
    root_auroc = {fsm_hash: sum(vals) / len(vals) for fsm_hash, vals in by_root.items()}

    return sum(root_auroc.values()) / len(root_auroc)


def _expected_detection_keys(corpus: FrozenCorpus, arms: tuple[str, ...] = DECLARED_ARMS) -> set[tuple[str, str, str, str, str, int]]:
    """The full `(spec_id, tier, split, regime, arm, checkpoint_seed)` key
    set, built from the corpus alone, BEFORE any scoring (guard 6). 455
    `(spec_id, tier)` cells x 2 arms x 3 seeds = 2730 for the real corpus."""
    cells = {(p.spec_id, p.tier) for p in corpus.pairs_for_split(dataset.TEST_STRUCTURAL)}
    return {
        (spec_id, tier, dataset.TEST_STRUCTURAL, "matched", arm, seed)
        for spec_id, tier in cells
        for arm in arms
        for seed in config.MODEL_SEEDS
    }


# ---------------------------------------------------------------------------
# Intervention (C1-int): registry audit and the four-energy scoring.
# ---------------------------------------------------------------------------


def _audit_registry(corpus: FrozenCorpus) -> dict[str, int]:
    """PROTOCOL.md §4.1: audit every one of the 30 registry quadruples BEFORE
    any scoring. Points (i)-(iv), (vi) below reuse `intervention.audit_quadruple`
    (never re-implemented); point (ii)'s literal FSM bit-identity and point
    (v)'s tensor-level dynamic-input identity are specific to this module and
    checked here directly. Runs the full registry rather than failing at the
    first bad quadruple, so the raised message (and the returned counts, on
    success) describe the whole audit, not just its first casualty."""
    registry = corpus.registry
    eval_fsm_hashes = {r.fsm_hash for r in corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)}

    counts = {
        "n_quadruples": len(registry),
        "distinct_fsm_hash": len({q.fsm_hash for q in registry}),
        "l1_verdicts_opposed": 0,
        "exactly_one_never_differs": 0,
        "non_never_properties_identical": 0,
        "traces_legal": 0,
        "fsm_bit_identical": 0,
        "dynamic_inputs_bit_identical": 0,
        "in_test_structural": 0,
    }
    failures: list[str] = []

    for q in registry:
        # `registry=registry` so audit_quadruple's own witnesses_unique check
        # runs (recorded implicitly inside `audit`), but this module's gate
        # below deliberately does NOT read `audit["passed"]`: that aggregate
        # also folds in `same_fsm_canonical` (subsumed by this module's own
        # stronger literal check just below) and `witnesses_unique`, which is
        # a corpus-BUILD-time property (PROTOCOL.md §4.1: the registry was
        # "audited for ... uniqueness of both language-difference witnesses"
        # when it was *constructed*) that this module's own six-point
        # checklist (i)-(vi) never asks it to re-verify -- and which the real
        # frozen registry does not in fact hold globally: two distinct FSM
        # roots legitimately sharing a short witness sequence is a real,
        # accepted outcome (measured: 12/30 quadruples here), the same
        # collision `test_intervention.py`'s own
        # `test_audit_quadruple_flags_point6_witness_reused_across_the_registry`
        # fixture demonstrates deliberately, not a defect to gate eval on.
        audit = audit_quadruple(q, registry=registry)
        counts["l1_verdicts_opposed"] += int(audit["verdicts_opposed"])
        counts["exactly_one_never_differs"] += int(audit["exactly_one_never_changed"])
        counts["non_never_properties_identical"] += int(audit["other_slots_identical"])
        counts["traces_legal"] += int(audit["traces_legal_for_fsm"])
        checklist_ok = (
            audit["verdicts_opposed"]
            and audit["exactly_one_never_changed"]
            and audit["other_slots_identical"]
            and audit["traces_legal_for_fsm"]
        )
        if not checklist_ok:
            failures.append(f"fsm_hash={q.fsm_hash}: audit_quadruple sub-check ((i)/(iii)/(iv)) failed: {audit}")

        # (ii) Literal dataclass bit-identity -- strictly stronger than
        # audit_quadruple's canonical-hash check (point 1), which would also
        # accept a merely-isomorphic relabelling.
        fsm_ok = q.spec_a.fsm == q.spec_b.fsm
        counts["fsm_bit_identical"] += int(fsm_ok)
        if not fsm_ok:
            failures.append(f"fsm_hash={q.fsm_hash}: spec_a.fsm and spec_b.fsm are not bit-identical")

        # (v) Encoded dynamic inputs, compared with torch.equal (not
        # allclose): encode_events takes no spec argument at all, so its two
        # calls below are definitionally identical -- kept for a complete,
        # symmetric checklist, not because it could ever fail. marginal and
        # spec_transitions/labels DO depend on spec.fsm, and are the checks
        # that actually exercise the "same FSM -> same encoding" argument.
        dynamics_ok = True
        for trace in (q.x, q.y):
            if not torch.equal(encode_events(trace), encode_events(trace)):
                dynamics_ok = False
            if not torch.equal(hard_state_marginal(q.spec_a.fsm, trace), hard_state_marginal(q.spec_b.fsm, trace)):
                dynamics_ok = False
        feats_a, feats_b = encode_spec(q.spec_a), encode_spec(q.spec_b)
        if not torch.equal(feats_a.transitions, feats_b.transitions) or not torch.equal(feats_a.labels, feats_b.labels):
            dynamics_ok = False
        counts["dynamic_inputs_bit_identical"] += int(dynamics_ok)
        if not dynamics_ok:
            failures.append(f"fsm_hash={q.fsm_hash}: encoded dynamic inputs differ between spec_a and spec_b")

        in_split = q.fsm_hash in eval_fsm_hashes
        counts["in_test_structural"] += int(in_split)
        if not in_split:
            failures.append(f"fsm_hash={q.fsm_hash}: not in {dataset.TEST_STRUCTURAL}")

    if counts["distinct_fsm_hash"] != len(registry):
        failures.append(
            f"registry has {len(registry)} quadruples but only {counts['distinct_fsm_hash']} distinct fsm_hash"
        )

    if failures:
        raise ValidationError(f"_audit_registry: {len(failures)} failure(s) over {len(registry)} quadruples: {failures[:5]}")
    return counts


def _score_trace_under_spec(model: EnergyModel, spec: Spec, events: tuple[str, ...]) -> EnergyOutput:
    """Score one trace under one spec directly through `EnergyModel.forward`,
    returning the full `EnergyOutput` (pooled `energy` plus the raw, ungated
    `step_property_energy` grid). Intervention quadruples have no
    `pair_hash`/`parent_pair_hash` to join against `train.FeatureCache`'s
    corpus-keyed cache, so this builds the four input tensors itself -- via
    the same `features.py` functions `train._stack` calls, at batch size 1.

    `_run_intervention` (below) only ever reads `.energy.item()`; Rock 4's
    `baselines.py` reuses this same function for `results/localisation.csv`
    and needs the per-step grid too, which is why this returns the whole
    `EnergyOutput` rather than the scalar alone."""
    event_dist = encode_events(events).unsqueeze(0)
    step_mask = torch.ones(1, len(events), dtype=torch.float64)
    if model.arm == "event_only":
        output = model(event_dist=event_dist, step_mask=step_mask)
    else:
        marginal = hard_state_marginal(spec.fsm, events).unsqueeze(0)
        feats = encode_spec(spec)
        output = model(
            event_dist=event_dist,
            step_mask=step_mask,
            state_marginal=marginal,
            spec_transitions=feats.transitions.unsqueeze(0),
            spec_labels=feats.labels.unsqueeze(0),
            spec_properties=feats.properties.unsqueeze(0),
            slot_mask=feats.slot_mask.unsqueeze(0),
        )
    return output


def _intervention_root_ids(registry: Sequence[InterventionQuadruple]) -> dict[str, str]:
    """`intervention_root_id = f"int{i:02d}"` where `i` is the index of the
    quadruple's `fsm_hash` in the SORTED list of registry `fsm_hash` values --
    deterministic and independent of `registry`'s own order, unlike
    `enumerate(registry)` directly, which would depend on file/list order."""
    sorted_hashes = sorted({q.fsm_hash for q in registry})
    return {h: f"int{i:02d}" for i, h in enumerate(sorted_hashes)}


# ---------------------------------------------------------------------------
# CSV / JSON writing.
# ---------------------------------------------------------------------------


def _format_value(value: object) -> object:
    """repr()-grade precision for floats (round-trips exactly); explicit
    True/False text for booleans; everything else passes through unchanged."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value)
    return value


def _write_csv(path: Path, rows: Sequence[dict], columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: _format_value(row[col]) for col in columns})


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _base_run_config(
    corpus: FrozenCorpus,
    checkpoints: Sequence[_Checkpoint],
    eval_fsm_hashes: set[str],
    eval_near_cluster_ids: set[int],
    *,
    declared_arms: list[str],
    regime_filter: str,
    expected_rows: int,
    observed_rows: int,
) -> dict:
    """Provenance fields common to both CSVs' run_config (PROTOCOL.md §7).
    `checkpoints` is whichever set actually produced the caller's rows --
    all six for detection, the three global ones for intervention -- so
    `train_fsm_hashes`/`train_near_cluster_ids` describe exactly what went
    into that file, never a different file's checkpoint set."""
    train_fsm_hashes = sorted(set().union(*(c.train_fsm_hashes for c in checkpoints)))
    train_near_cluster_ids = sorted(_near_cluster_ids_of(corpus, train_fsm_hashes))
    return {
        "git_commit": train._git("rev-parse", "HEAD"),
        "config": config.FrozenConfig().to_dict(),
        "config_hash": config.FrozenConfig().config_hash(),
        "corpus_manifest_commit": corpus.manifest["git_commit"],
        "corpus_seed": corpus.manifest["seed"],
        "materialized_file_hashes": corpus.manifest["materialized_file_hashes"],
        "checkpoints": [_checkpoint_provenance(c) for c in checkpoints],
        "train_fsm_hashes": train_fsm_hashes,
        "train_near_cluster_ids": train_near_cluster_ids,
        "eval_fsm_hashes": sorted(eval_fsm_hashes),
        "eval_near_cluster_ids": sorted(eval_near_cluster_ids),
        "intersections": {
            "fsm_hash": len(eval_fsm_hashes & set(train_fsm_hashes)),
            "near_cluster_id": len(eval_near_cluster_ids & set(train_near_cluster_ids)),
        },
        "seeds": {
            "model_seeds": list(config.MODEL_SEEDS),
            "data_seed": config.DATA_SEED,
            "eval_seed": config.EVAL_SEED,
        },
        "declared_arms": declared_arms,
        "expected_rows": expected_rows,
        "observed_rows": observed_rows,
        "split_filter": dataset.TEST_STRUCTURAL,
        "regime_filter": regime_filter,
    }


# ---------------------------------------------------------------------------
# The two registries.
# ---------------------------------------------------------------------------


def _run_detection(
    corpus: FrozenCorpus,
    checkpoints: Sequence[_Checkpoint],
    eval_fsm_hashes: set[str],
    eval_near_cluster_ids: set[int],
    out_csv: Path,
    out_run_config: Path,
) -> dict:
    test_pairs = corpus.pairs_for_split(dataset.TEST_STRUCTURAL)
    full_examples = [_full_length_pair(p) for p in test_pairs]
    expected = _expected_detection_keys(corpus)

    cells: dict[tuple[str, str], list[PrefixPair]] = defaultdict(list)
    examples_by_spec: dict[str, list[PrefixPair]] = defaultdict(list)
    for e in full_examples:
        cells[(e.spec_id, e.tier)].append(e)
        examples_by_spec[e.spec_id].append(e)

    cache = train.FeatureCache(corpus)
    rows: list[dict] = []
    point_estimates: dict[str, dict[int, float]] = defaultdict(dict)
    pooled_point_estimates: dict[str, dict[int, float]] = defaultdict(dict)

    for ckpt in checkpoints:
        model = ckpt.build_model()
        model.eval()
        with torch.no_grad():
            energies_by_hash = _score_all(model, cache, full_examples, ckpt.arm)

        arm_rows: list[dict] = []
        for (spec_id, tier), members in cells.items():
            pos_e = [energies_by_hash[m.parent_pair_hash][0] for m in members]
            neg_e = [energies_by_hash[m.parent_pair_hash][1] for m in members]
            fsm_hash = members[0].fsm_hash
            row = {
                "spec_id": spec_id,
                "tier": tier,
                "split": dataset.TEST_STRUCTURAL,
                "regime": "matched",
                "arm": ckpt.arm,
                "checkpoint_seed": ckpt.model_seed,
                "fsm_hash": fsm_hash,
                "near_cluster_id": corpus.manifest["near_cluster_assignment"][fsm_hash]["near_cluster_id"],
                "n_pairs": len(members),
                "n_pos": len(pos_e),
                "n_neg": len(neg_e),
                "auroc": _auroc(pos_e, neg_e),
                "paired_ranking_accuracy": _paired_ranking_accuracy(pos_e, neg_e),
                "mean_energy_pos": sum(pos_e) / len(pos_e),
                "mean_energy_neg": sum(neg_e) / len(neg_e),
                "checkpoint_sha256": ckpt.sha256,
                "config_hash": ckpt.config_hash,
                "corpus_manifest_commit": ckpt.corpus_manifest_commit,
            }
            rows.append(row)
            arm_rows.append(row)

        point_estimates[ckpt.arm][ckpt.model_seed] = _fsm_macro_auroc(corpus, arm_rows)
        pooled_point_estimates[ckpt.arm][ckpt.model_seed] = _pooled_fsm_macro_auroc(corpus, energies_by_hash, examples_by_spec)

    _assert_expected_vs_observed(expected, rows, _DETECTION_KEY_FIELDS)
    _assert_no_nan_inf(rows, _DETECTION_NUMERIC_FIELDS)
    heldout_counts = _assert_min_heldout_fsms(rows)
    _assert_both_labels_present(rows)

    rows.sort(key=lambda r: (r["spec_id"], r["tier"], r["arm"], r["checkpoint_seed"]))
    _write_csv(out_csv, rows, DETECTION_COLUMNS)

    run_config = _base_run_config(
        corpus, checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        declared_arms=list(DECLARED_ARMS), regime_filter="matched",
        expected_rows=len(expected), observed_rows=len(rows),
    )
    run_config["min_heldout_fsms"] = heldout_counts
    run_config["point_estimates"] = {arm: dict(seeds) for arm, seeds in point_estimates.items()}
    run_config["pooled_point_estimates"] = {arm: dict(seeds) for arm, seeds in pooled_point_estimates.items()}
    _write_json(out_run_config, run_config)

    return {
        "rows": len(rows),
        "expected_rows": len(expected),
        "min_heldout_fsms": heldout_counts,
        "point_estimates": run_config["point_estimates"],
        "pooled_point_estimates": run_config["pooled_point_estimates"],
    }


def _run_intervention(
    corpus: FrozenCorpus,
    global_checkpoints: Sequence[_Checkpoint],
    eval_fsm_hashes: set[str],
    eval_near_cluster_ids: set[int],
    out_csv: Path,
    out_run_config: Path,
) -> dict:
    audit_counts = _audit_registry(corpus)

    root_id_by_hash = _intervention_root_ids(corpus.registry)
    expected = {(root_id, seed) for root_id in root_id_by_hash.values() for seed in config.MODEL_SEEDS}

    rows: list[dict] = []
    for ckpt in global_checkpoints:
        model = ckpt.build_model()
        model.eval()
        with torch.no_grad():
            for q in corpus.registry:
                e_a_x = _score_trace_under_spec(model, q.spec_a, q.x).energy.item()
                e_a_y = _score_trace_under_spec(model, q.spec_a, q.y).energy.item()
                e_b_x = _score_trace_under_spec(model, q.spec_b, q.x).energy.item()
                e_b_y = _score_trace_under_spec(model, q.spec_b, q.y).energy.item()
                rank_a_ok = e_a_x < e_a_y
                rank_b_ok = e_b_x > e_b_y
                rows.append(
                    {
                        "intervention_root_id": root_id_by_hash[q.fsm_hash],
                        "checkpoint_seed": ckpt.model_seed,
                        "arm": ckpt.arm,
                        "fsm_hash": q.fsm_hash,
                        "horizon": q.horizon,
                        "spec_a_id": identity.planning_hash(q.spec_a),
                        "spec_b_id": identity.planning_hash(q.spec_b),
                        "energy_a_x": e_a_x,
                        "energy_a_y": e_a_y,
                        "energy_b_x": e_b_x,
                        "energy_b_y": e_b_y,
                        "rank_a_ok": rank_a_ok,
                        "rank_b_ok": rank_b_ok,
                        "flip": rank_a_ok and rank_b_ok,
                        "checkpoint_sha256": ckpt.sha256,
                        "config_hash": ckpt.config_hash,
                        "corpus_manifest_commit": ckpt.corpus_manifest_commit,
                    }
                )

    _assert_expected_vs_observed(expected, rows, _INTERVENTION_KEY_FIELDS)
    _assert_no_nan_inf(rows, _INTERVENTION_NUMERIC_FIELDS)

    rows.sort(key=lambda r: (r["intervention_root_id"], r["checkpoint_seed"]))
    _write_csv(out_csv, rows, INTERVENTION_COLUMNS)

    flip_rate = sum(1 for r in rows if r["flip"]) / len(rows) if rows else 0.0
    run_config = _base_run_config(
        corpus, global_checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        declared_arms=["global"], regime_filter="not_applicable_to_intervention_quadruples",
        expected_rows=len(expected), observed_rows=len(rows),
    )
    run_config["registry_audit"] = audit_counts
    run_config["flip_rate"] = flip_rate
    _write_json(out_run_config, run_config)

    return {"rows": len(rows), "expected_rows": len(expected), "flip_rate": flip_rate, "registry_audit": audit_counts}


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------


def run_evaluation(
    corpus: FrozenCorpus | None = None,
    *,
    checkpoint_dir: Path = train.DEFAULT_CHECKPOINT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    frozen: config.FrozenConfig | None = None,
) -> dict:
    """Score the six HEAD checkpoints against `test_structural` and write
    `detection.csv`/`intervention.csv` plus their `run_config.json`s under
    `results_dir`. Every guard in A.5 runs before its file is written; a
    failing guard leaves no (or no updated) CSV on disk.

    Returns a summary dict: row counts, `MIN_HELDOUT_FSMS` counts, and the
    FSM-macro point estimates (plain and pooled) for detection; row count
    and flip rate for intervention.
    """
    torch.set_num_threads(config.TORCH_THREADS)
    checkpoint_dir = Path(checkpoint_dir)
    results_dir = Path(results_dir)
    corpus = corpus if corpus is not None else dataset.load_corpus()

    checkpoints = _load_checkpoints(checkpoint_dir, results_dir / "training_runs.json")
    _guard_stale_checkpoints(checkpoints, frozen.config_hash() if frozen is not None else None)
    _guard_artifact_hashes(checkpoints, corpus)
    _guard_commit_consistency(checkpoints)

    eval_fsm_hashes = {r.fsm_hash for r in corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)}
    eval_near_cluster_ids = _near_cluster_ids_of(corpus, eval_fsm_hashes)
    _guard_split_mismatch(checkpoints, eval_fsm_hashes)
    _guard_proximity_leak(corpus, checkpoints, eval_near_cluster_ids)

    detection_summary = _run_detection(
        corpus, checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        results_dir / "detection.csv", results_dir / "detection.run_config.json",
    )
    global_checkpoints = [c for c in checkpoints if c.arm == "global"]
    intervention_summary = _run_intervention(
        corpus, global_checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        results_dir / "intervention.csv", results_dir / "intervention.run_config.json",
    )

    return {"detection": detection_summary, "intervention": intervention_summary, "guards_passed": True}

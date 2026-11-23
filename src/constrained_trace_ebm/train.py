"""`ctebm train` -- the L3 training loop, its preflight, and the M4 gate.

**M4 is the moment the first learned number could influence a human**, and it
must be provably later than M3 (the `pre-registration` tag). The preflight below
exists so that everything checkable about a run can be checked *without* taking
an optimiser step: artifacts resolved, hashes matched, splits confirmed, config
frozen, provenance written. `--preflight` produces no checkpoint and crosses no
gate; the first optimiser step of the first real run is M4, and it is stamped
before it happens, not after.

**What the loop refuses to do, and why each refusal is here.**

- It **never generates or relabels an example on the fly**. Everything comes from
  the frozen corpus through `dataset.load_corpus`, whose per-file sha256 must
  match the committed manifest. A generator in the training loop would make the
  training set a function of the code version rather than of the manifest.
- It **never touches `test_structural`**. The split filter is applied at load
  and asserted again per batch; `assert_no_heldout` raises rather than warns.
  R9 is not a convention here, it is a guard.
- It **keeps three RNG streams apart** -- model init, data order, evaluation --
  seeded from `config.MODEL_SEEDS`, `config.DATA_SEED`, `config.EVAL_SEED`. One
  shared generator would make "three independent checkpoints" false while every
  count still read three.
- It **selects on dev and only on dev**, by paired ranking accuracy, ties
  resolved to the earliest evaluation (§4.6, §4.8).
- It **batches homogeneously in prefix length**, so no padding is ever fed to
  the encoder. This is stricter than the padding-invariance property it
  replaces: with every member of a batch the same length, an example's energy
  cannot depend on its batch mates through a mask at all.

**Feature caching, and the one thing that makes it correct.** The state marginal
is *causal* -- row `t` depends only on events `0..t-1` -- so the marginal of a
length-`L` prefix is exactly the first `L + 1` rows of its parent trace's
marginal. Computing it once per parent trace and slicing per prefix is therefore
not an approximation, and it turns ~11 recomputations per parent into one. The
same caching applies to `encode_spec`, which is a pure function of the spec.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch

from constrained_trace_ebm import config, dataset, pairs
from constrained_trace_ebm.dataset import DEV, FIT, FrozenCorpus
from constrained_trace_ebm.features import (
    _K_OFFSET,
    _TRIGGER_OFFSET,
    encode_events,
    encode_spec,
    hard_state_marginal,
)
from constrained_trace_ebm.fsm import Spec
from constrained_trace_ebm.losses import (
    classifier_bce_loss,
    classifier_energy_equivalent,
    margin_loss,
    paired_ranking_accuracy,
)
from constrained_trace_ebm.model import BinaryClassifier, EnergyModel, set_compute_dtype
from constrained_trace_ebm.model_v2 import RecursiveEnergy
from constrained_trace_ebm.pairs import PrefixPair
from constrained_trace_ebm.validate import ValidationError

DEFAULT_CHECKPOINT_DIR = Path("results/checkpoints")
MOMENTS_PATH = Path("results/moments.json")
PRE_REGISTRATION_TAG = "pre-registration"


# ---------------------------------------------------------------------------
# Provenance and the M3/M4 moments.
# ---------------------------------------------------------------------------


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def m3_commit() -> str:
    """The commit the `pre-registration` tag resolves to. Read from git rather
    than from a constant: a constant would still say the right thing after the
    tag was moved."""
    resolved = _git("rev-list", "-n1", PRE_REGISTRATION_TAG)
    if not resolved:
        raise ValidationError(
            f"the {PRE_REGISTRATION_TAG!r} tag does not resolve; M3 must exist before any training run (R9)"
        )
    return resolved


def m3_timestamp() -> str:
    return _git("log", "-1", "--format=%cI", PRE_REGISTRATION_TAG)


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    try:
        subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, descendant], check=True, capture_output=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def declare_m4(run: dict, path: Path = MOMENTS_PATH) -> dict:
    """Stamp M4 **before** the first optimiser step of the very first run.

    Written before the step rather than after, because the point of the moment
    is to mark when learned numbers *became possible*, and a stamp written
    afterwards is a stamp that could have been written after seeing them. If the
    file already carries an M4, it is left untouched and returned -- M4 happens
    once.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    moments = json.loads(path.read_text()) if path.exists() else {}
    if "M4" in moments:
        return moments

    commit = m3_commit()
    head = _git("rev-parse", "HEAD")
    if not _is_ancestor(commit, head):
        raise ValidationError(
            f"HEAD {head[:8]} does not descend from the M3 commit {commit[:8]}; refusing to declare M4"
        )

    moments["M3"] = {"tag": PRE_REGISTRATION_TAG, "commit": commit, "timestamp": m3_timestamp()}
    moments["M4"] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "commit": head,
        "declared_before_first_optimiser_step": True,
        **run,
    }
    path.write_text(json.dumps(moments, indent=2, sort_keys=True) + "\n")
    return moments


# ---------------------------------------------------------------------------
# Batching: homogeneous in prefix length, so no padding ever reaches the model.
# ---------------------------------------------------------------------------


def _marginal_job(job: tuple) -> torch.Tensor:
    return hard_state_marginal(*job)


class FeatureCache:
    """Per-parent-trace state marginals and per-spec encodings.

    Correct because the state marginal is causal: the marginal of a length-`L`
    prefix is exactly the first `L + 1` rows of its parent's. Slicing is
    therefore identical to recomputing, not an approximation of it.
    """

    def __init__(self, corpus: FrozenCorpus, extra_specs: dict[str, Spec] | None = None) -> None:
        self._corpus = corpus
        self._extra = extra_specs or {}  # jalon 1: option-E rules, not in the frozen corpus
        self._marginals: dict[tuple[str, str], torch.Tensor] = {}
        self._specs: dict[str, object] = {}

    def spec(self, spec_id: str) -> Spec:
        return self._extra[spec_id] if spec_id in self._extra else self._corpus.specs[spec_id].spec

    def spec_features(self, spec_id: str):
        if spec_id not in self._specs:
            self._specs[spec_id] = encode_spec(self.spec(spec_id))
        return self._specs[spec_id]

    def marginal(self, spec_id: str, parent_pair_hash: str, side: str, events: tuple[str, ...], length: int):
        key = (parent_pair_hash, side)
        if key not in self._marginals:
            parent = self._parent_trace(parent_pair_hash, side)
            # Option-E pairs have no corpus parent and are always full length: the trace is its own parent.
            self._marginals[key] = hard_state_marginal(self.spec(spec_id).fsm, events if parent is None else parent)
        return self._marginals[key][: length + 1]

    def warm(self, examples: list[PrefixPair], processes: int | None = None) -> int:
        """Compute every marginal the examples will ask for, in parallel, before training. Lazily, the first
        epoch on a GPU waited for the CPU (M1: 0.2 s/step instead of 0.045, Modal, 17/11). Same function,
        same inputs as `marginal`: the cache holds the same tensors either way. Returns how many it computed."""
        jobs: dict[tuple[str, str], tuple] = {}
        for e in examples:
            for side in ("positive", "negative"):
                key = (e.parent_pair_hash, side)
                if key not in self._marginals and key not in jobs:
                    parent = self._parent_trace(e.parent_pair_hash, side)
                    events = (e.positive if side == "positive" else e.negative) if parent is None else parent
                    jobs[key] = (self.spec(e.spec_for(side)).fsm, tuple(events))
        if jobs:
            with ProcessPoolExecutor(processes) as pool:
                for key, marginal in zip(jobs, pool.map(_marginal_job, jobs.values(), chunksize=256)):
                    self._marginals[key] = marginal
        return len(jobs)

    def _parent_trace(self, parent_pair_hash: str, side: str) -> tuple[str, ...] | None:
        if not hasattr(self, "_by_hash"):
            self._by_hash = {p.pair_hash: p for p in self._corpus.pairs}
        parent = self._by_hash.get(parent_pair_hash)
        if parent is None:
            return None
        return parent.positive if side == "positive" else parent.negative


def batches(examples: list[PrefixPair], batch_size: int, rng: random.Random | None) -> list[list[PrefixPair]]:
    """Length-homogeneous batches. `rng=None` gives a deterministic order, used
    for evaluation so a dev score never depends on shuffling."""
    by_length: dict[int, list[PrefixPair]] = defaultdict(list)
    for example in examples:
        by_length[example.length].append(example)

    out: list[list[PrefixPair]] = []
    for length in sorted(by_length):
        group = by_length[length]
        if rng is not None:
            rng.shuffle(group)
        for start in range(0, len(group), batch_size):
            chunk = group[start : start + batch_size]
            if chunk:
                out.append(chunk)
    if rng is not None:
        rng.shuffle(out)
    return out


def _stack(cache: FeatureCache, batch: list[PrefixPair], side: str, arm: str) -> dict:
    events = [e.positive if side == "positive" else e.negative for e in batch]
    length = batch[0].length
    if any(len(ev) != length for ev in events):
        raise ValidationError("_stack: batch is not homogeneous in length")

    inputs = {
        "event_dist": torch.stack([encode_events(ev) for ev in events]),
        "step_mask": torch.ones(len(batch), length, dtype=torch.float64),
    }
    if arm == "event_only":
        return inputs

    features = [cache.spec_features(e.spec_for(side)) for e in batch]
    inputs["state_marginal"] = torch.stack(
        [cache.marginal(e.spec_for(side), e.parent_pair_hash, side, ev, length) for e, ev in zip(batch, events)]
    )
    inputs["spec_transitions"] = torch.stack([f.transitions for f in features])
    inputs["spec_labels"] = torch.stack([f.labels for f in features])
    inputs["spec_properties"] = torch.stack([f.properties for f in features])
    inputs["slot_mask"] = torch.stack([f.slot_mask for f in features])
    if arm in M3_ARMS:
        if arm.endswith("_blind"):
            inputs["spec_properties"] = torch.zeros_like(inputs["spec_properties"])
        elif arm.endswith("_khid"):
            inputs["spec_properties"] = inputs["spec_properties"].clone()
            inputs["spec_properties"][..., _K_OFFSET] = 0.0
    if arm in CONTROL_ARMS:
        _mask_control(inputs, arm)
    return inputs


# Jalon 1 learned controls (protocol, « Les modèles et les contrôles »): M1 with part of its input hidden.
CONTROL_ARMS = ("c0", "c1p", "c2")
M2_ARMS = ("m2_number", "m2_marks")
M3_ARMS = tuple(f"m3{size}{suffix}" for size in ("s", "l") for suffix in ("", "_blind", "_khid", "_eq"))


def _mask_control(inputs: dict, arm: str) -> None:
    """c0: the rule entirely hidden (properties and machine; one constant slot left so the energy
    still sums over steps). c1p: the trace hidden, the whole rule visible. c2: in every slot the
    trigger and the response hidden, the deadline left (only RespondWithin fills those fields)."""
    if arm == "c0":
        for key in ("spec_properties", "spec_transitions", "spec_labels"):
            inputs[key] = torch.zeros_like(inputs[key])
        inputs["slot_mask"] = torch.zeros_like(inputs["slot_mask"])
        inputs["slot_mask"][:, 0] = 1.0
    elif arm == "c1p":
        inputs["event_dist"] = torch.zeros_like(inputs["event_dist"])
        inputs["state_marginal"] = torch.zeros_like(inputs["state_marginal"])
    else:
        props = inputs["spec_properties"].clone()
        props[:, :, _TRIGGER_OFFSET:_K_OFFSET] = 0.0
        inputs["spec_properties"] = props


def on_device(model, inputs: dict) -> dict:
    """The stacked inputs are built on the CPU; a model trained on a GPU reads them there."""
    param = next(model.parameters())
    if param.device.type == "cpu":
        return inputs  # the models cast to their own dtype; the float64 path stays as it was
    return {k: v.to(param.device, param.dtype) if v.is_floating_point() else v.to(param.device) for k, v in inputs.items()}


PRECISIONS = ("float64", "float32", "bf16")  # bf16 = float32 weights, state and energy, bf16 autocast for the products


def _build_model(arm: str) -> EnergyModel | BinaryClassifier:
    """`binary_classifier` gets its own class (`model.BinaryClassifier`, not
    a fourth `EnergyModel` arm -- see `TRAINABLE_ARMS`); every other
    trainable arm still goes through `EnergyModel`."""
    if arm in M3_ARMS:
        from constrained_trace_ebm.model_v3 import StatefulEnergy
        return StatefulEnergy(arm[2].upper(), equality=arm.endswith("_eq"))
    if arm == "binary_classifier":
        return BinaryClassifier()
    if arm in M2_ARMS:
        return RecursiveEnergy(marks=arm == "m2_marks")
    return EnergyModel(arm="global" if arm in CONTROL_ARMS else arm)


def energies(model: EnergyModel | BinaryClassifier, cache: FeatureCache, batch: list[PrefixPair], arm: str):
    """Returns `(pos, neg)` always on the shared "higher = more violating"
    energy scale (`model.EnergyOutput.energy`'s convention), regardless of
    arm. For `binary_classifier` this is `classifier_energy_equivalent`
    applied to the model's own `logit_valid` (`model.ClassifierOutput`'s
    convention is the opposite one -- higher means more valid). Returning a
    uniform scale here is what lets `evaluate`, `paired_ranking_accuracy`
    and `select_winner` stay arm-agnostic below: only this function and
    `train_one`'s loss branch need to know the classifier's raw output
    means something different.
    """
    pos_out = model(**on_device(model, _stack(cache, batch, "positive", arm)))
    neg_out = model(**on_device(model, _stack(cache, batch, "negative", arm)))
    if arm == "binary_classifier":
        return classifier_energy_equivalent(pos_out.logit_valid), classifier_energy_equivalent(neg_out.logit_valid)
    # M2 in training returns one energy per outer loop, [n_outer, B]: flattened, the
    # margin loss averages over the loops, which is the deep supervision of §11.8.
    return pos_out.energy.reshape(-1), neg_out.energy.reshape(-1)


# ---------------------------------------------------------------------------
# The run.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    arm: str
    grid_index: int
    model_seed: int
    best_dev_accuracy: float
    best_step: int
    final_loss: float
    steps: int
    nonfinite_losses: int
    wall_seconds: float
    checkpoint_path: str
    checkpoint_sha256: str
    dev_curve: tuple[dict, ...] = ()


def assert_no_heldout(examples: list[PrefixPair], corpus: FrozenCorpus, allowed: set[str]) -> None:
    """R9, enforced. Checked against the corpus's own split labels rather than
    against the caller's intent, so a mislabelled example cannot pass."""
    offenders = [e.parent_pair_hash for e in examples if corpus.roots[e.fsm_hash].tuning_split not in allowed]
    if offenders:
        raise ValidationError(f"{len(offenders)} example(s) outside {sorted(allowed)}: {offenders[:3]}")


def dev_subsample(corpus: FrozenCorpus, size: int = config.DEV_EVAL_PAIRS) -> list[PrefixPair]:
    """A fixed, deterministic, stratified dev slice, identical for every arm,
    configuration and seed (§4.8). Drawn by sorted key, not by an RNG, so it does
    not depend on any seed a run might vary."""
    everything = pairs.build_training_pairs(corpus, DEV)
    by_cell: dict[tuple[str, int], list[PrefixPair]] = defaultdict(list)
    for example in everything:
        by_cell[(example.tier, example.horizon)].append(example)

    cells = sorted(by_cell)
    per_cell = size // len(cells)
    chosen: list[PrefixPair] = []
    for cell in cells:
        ordered = sorted(by_cell[cell], key=lambda e: (e.parent_pair_hash, e.length))
        chosen.extend(ordered[:per_cell])
    return chosen


def evaluate(model: EnergyModel | BinaryClassifier, cache: FeatureCache, examples: list[PrefixPair], arm: str) -> float:
    model.eval()
    correct = 0.0
    total = 0
    with torch.no_grad():
        for batch in batches(examples, config.BATCH_SIZE, rng=None):
            pos, neg = energies(model, cache, batch, arm)
            correct += paired_ranking_accuracy(pos, neg) * len(batch)
            total += len(batch)
    model.train()
    return correct / total if total else 0.0


def _write_checkpoint(
    path: Path,
    *,
    arm: str,
    grid_index: int,
    point: config.GridPoint,
    model_seed: int,
    state_dict: dict,
    best_dev_accuracy: float,
    best_step: int,
    frozen: config.FrozenConfig,
    corpus: FrozenCorpus,
    training: list[PrefixPair],
    precision: str = "float64",
) -> None:
    """The checkpoint payload, factored out so a rung checkpoint (written
    mid-run, at a step count short of the full budget) and the final
    checkpoint carry exactly the same provenance fields."""
    torch.save(
        {
            "arm": arm,
            "grid_index": grid_index,
            "grid_point": asdict(point),
            "model_seed": model_seed,
            "state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},  # a GPU run loads on the Mac
            "best_dev_accuracy": best_dev_accuracy,
            "best_step": best_step,
            "config_hash": frozen.config_hash(),
            "config": frozen.to_dict(),
            "corpus_manifest_commit": corpus.manifest["git_commit"],
            "corpus_seed": corpus.manifest["seed"],
            "materialized_file_hashes": corpus.manifest["materialized_file_hashes"],
            "train_fsm_hashes": sorted({e.fsm_hash for e in training}),
            # PROTOCOL.md §7: checkpoint provenance must record the real
            # near-cluster ids (ints), not a second copy of fsm_hash under a
            # name that says otherwise -- joined via manifest.near_cluster_assignment,
            # the same source dataset.py reads them from.
            "train_near_cluster_ids": sorted(
                {corpus.manifest["near_cluster_assignment"][e.fsm_hash]["near_cluster_id"] for e in training}
            ),
            "git_commit": _git("rev-parse", "HEAD") or os.environ.get("CTE_GIT_COMMIT", ""),  # Modal: no git
            "precision": precision,  # training precision; evaluation reads the weights back in float64
        },
        path,
    )


def train_one(
    corpus: FrozenCorpus,
    *,
    arm: str,
    grid_index: int,
    model_seed: int,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    budget: int | None = None,
    frozen: config.FrozenConfig | None = None,
    rung_steps: tuple[int, ...] = (),
    training_examples: list[PrefixPair] | None = None,
    dev_examples: list[PrefixPair] | None = None,
    cache: FeatureCache | None = None,
    declare_moment: bool = True,
    precision: str = "float64",
    device: str = "cpu",
    log=None,
    compile_model: bool = False,
    progress_every: int = 0,
) -> RunResult:
    """One (arm, grid point, model seed) run. Returns measured numbers only.

    `budget`, if given, rebuilds `frozen` at that step count rather than merely
    overriding the loop bound -- so the config hash written to the checkpoint
    always names the budget actually run, never the default's.
    """
    frozen = frozen if frozen is not None else config.FrozenConfig()
    if budget is not None and budget != frozen.training_budget_steps:
        frozen = dataclasses.replace(frozen, training_budget_steps=budget)
    steps = frozen.training_budget_steps
    if steps is None:
        raise ValidationError("train_one: no step budget; PROTOCOL.md §4.8 requires it frozen before any run")
    # A rung writes whatever `best_state` holds at that step, and `best_state`
    # only advances on a dev evaluation. A rung off the dev-eval grid would
    # therefore silently checkpoint a state up to dev_eval_every_steps-1 steps
    # stale -- a wrong provenance no downstream guard can detect.
    bad_rungs = [r for r in rung_steps if r > steps or r % frozen.dev_eval_every_steps != 0]
    if bad_rungs:
        raise ValidationError(
            f"train_one: rung_steps {bad_rungs} must each be <= the budget ({steps}) and a multiple of "
            f"dev_eval_every_steps ({frozen.dev_eval_every_steps}); otherwise the rung checkpoints a stale state"
        )
    point = frozen.grid[grid_index]

    cache = cache or FeatureCache(corpus)
    training = training_examples if training_examples is not None else pairs.build_training_pairs(corpus, FIT)
    dev = dev_examples if dev_examples is not None else dev_subsample(corpus)
    assert_no_heldout(list(training), corpus, {FIT})
    assert_no_heldout(list(dev), corpus, {DEV})

    if precision not in PRECISIONS:
        raise ValidationError(f"train_one: precision {precision!r} not in {PRECISIONS}")
    set_compute_dtype(torch.float64 if precision == "float64" else torch.float32)
    try:
        return _train_loop(corpus, arm=arm, grid_index=grid_index, model_seed=model_seed, checkpoint_dir=checkpoint_dir,
                           frozen=frozen, steps=steps, point=point, rung_steps=rung_steps, cache=cache,
                           training=training, dev=dev, declare_moment=declare_moment, precision=precision, device=device,
                           log=log, compile_model=compile_model, progress_every=progress_every)
    finally:
        set_compute_dtype(torch.float64)  # evaluation, and any later run in this process, back in float64


def _train_loop(corpus, *, arm, grid_index, model_seed, checkpoint_dir, frozen, steps, point, rung_steps, cache,
                training, dev, declare_moment, precision, device, log, compile_model, progress_every) -> RunResult:
    amp = torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=precision == "bf16")
    torch.manual_seed(model_seed)
    model = _build_model(arm).to(device)
    # Training steps only: evaluation keeps the plain module (M2 halts on a data-dependent test there).
    forward = torch.compile(model) if compile_model else model
    model.train()
    optimiser = torch.optim.Adam(
        model.parameters(), lr=point.learning_rate, weight_decay=point.weight_decay
    )
    data_rng = random.Random(frozen.data_seed + model_seed)

    if declare_moment:
        declare_m4(
            {
                "arm": arm,
                "grid_index": grid_index,
                "model_seed": model_seed,
                "config_hash": frozen.config_hash(),
                "corpus_manifest_commit": corpus.manifest["git_commit"],
                "corpus_seed": corpus.manifest["seed"],
            }
        )

    best_accuracy, best_step, best_state = -1.0, -1, None
    dev_curve: list[dict] = []
    nonfinite = 0
    last_loss = float("nan")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    step = 0
    window: list[tuple[float, float, float, float]] = []  # loss, mean E_pos, mean E_neg, share with margin met
    while step < steps:
        for batch in batches(list(training), frozen.batch_size, data_rng):
            if step >= steps:
                break
            with amp:
                pos, neg = energies(forward, cache, batch, arm)
            if arm == "binary_classifier":
                # `point.margin` is still read from the same 8-point grid
                # every arm runs in full (PROTOCOL.md:801), but a BCE head
                # has no margin to bound -- see TRAINABLE_ARMS for what that
                # makes of this arm's grid.
                loss = classifier_bce_loss(pos, neg)
            else:
                loss = margin_loss(pos, neg, margin=point.margin, alpha=frozen.scale_regulariser_alpha)
            if not torch.isfinite(loss):
                nonfinite += 1
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            last_loss = loss.item()
            step += 1
            if progress_every and log is not None:
                p_, n_ = pos.detach().float(), neg.detach().float()
                window.append((last_loss, p_.mean().item(), n_.mean().item(),
                               (n_ - p_ >= point.margin).float().mean().item()))
                if step % progress_every == 0 or step == steps:
                    losses = [w[0] for w in window]
                    grads = [q.grad.detach().norm() for q in model.parameters() if q.grad is not None]
                    log({"kind": "progress", "step": step, "loss_mean": sum(losses) / len(losses),
                         "loss_max": max(losses), "nonfinite_total": nonfinite,
                         "e_pos": sum(w[1] for w in window) / len(window), "e_neg": sum(w[2] for w in window) / len(window),
                         "margin_met": sum(w[3] for w in window) / len(window),
                         "grad_norm": float(torch.stack(grads).norm()) if grads else 0.0,
                         "seconds": round(time.time() - started, 1)})
                    window = []
            if step % frozen.dev_eval_every_steps == 0 or step == steps:
                with amp:
                    accuracy = evaluate(model, cache, dev, arm)
                # Strictly greater: ties keep the earliest evaluation (§4.8).
                if accuracy > best_accuracy:
                    best_accuracy, best_step = accuracy, step
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                dev_curve.append({"step": step, "dev_accuracy": accuracy, "loss": last_loss})
                if log is not None:  # a long run reports its curve as it goes (Modal logs)
                    log(dev_curve[-1])
                if step in rung_steps:
                    rung_path = checkpoint_dir / f"{arm}_g{grid_index}_s{model_seed}_rung{step}.pt"
                    _write_checkpoint(
                        rung_path,
                        arm=arm, grid_index=grid_index, point=point, model_seed=model_seed,
                        state_dict=best_state if best_state is not None else model.state_dict(),
                        best_dev_accuracy=best_accuracy, best_step=best_step,
                        frozen=dataclasses.replace(frozen, training_budget_steps=step),
                        corpus=corpus, training=training, precision=precision,
                    )

    name = f"{arm}_g{grid_index}_s{model_seed}.pt"
    path = checkpoint_dir / name
    _write_checkpoint(
        path,
        arm=arm, grid_index=grid_index, point=point, model_seed=model_seed,
        state_dict=best_state if best_state is not None else model.state_dict(),
        best_dev_accuracy=best_accuracy, best_step=best_step,
        frozen=frozen, corpus=corpus, training=training, precision=precision,
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    return RunResult(
        arm=arm,
        grid_index=grid_index,
        model_seed=model_seed,
        best_dev_accuracy=best_accuracy,
        best_step=best_step,
        final_loss=last_loss,
        steps=step,
        nonfinite_losses=nonfinite,
        wall_seconds=time.time() - started,
        checkpoint_path=str(path),
        checkpoint_sha256=digest,
        dev_curve=tuple(dev_curve),
    )


RUNS_PATH = Path("results/training_runs.json")


def select_winner(results: list[RunResult]) -> RunResult:
    """§4.6's selection rule: highest paired dev ranking accuracy, ties broken by
    lowest learning rate, then weight decay, then margin -- declared in advance,
    applied identically to every arm."""
    grid = config.FrozenConfig().grid
    return min(results, key=lambda r: (-r.best_dev_accuracy, config.tie_break_key(grid[r.grid_index])))


def run_arm(
    corpus: FrozenCorpus,
    arm: str,
    *,
    training: list[PrefixPair],
    dev: list[PrefixPair],
    cache: FeatureCache,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    frozen: config.FrozenConfig | None = None,
    rung_steps: tuple[int, ...] = (),
    grid_indices: tuple[int, ...] | None = None,
    on_result=None,
) -> dict:
    """All 8 grid points at seed 0, then the winner at seeds 1 and 2.

    The winner's seed-0 run **is** one of the eight, so it is not retrained: 10
    runs per arm, not 11. Every arm receives the same 8 points in the same order
    (§4.6) -- giving one arm more attempts would advantage it silently.

    `grid_indices` restricts which points run, and **must not be used to tune**:
    §4.6's "every arm runs all 8 configurations" is the fairness property the
    default upholds, and narrowing it for one arm of a comparison would break
    exactly that. It exists for a re-run that extends an **already-selected**
    winner -- the R-d learning curve, where re-tuning all 8 points at ten times
    the budget would both cost ~52 h instead of ~18 h and change which
    configuration is being extended, making the curve's two ends incomparable.
    """
    frozen = frozen if frozen is not None else config.FrozenConfig()
    indices = grid_indices if grid_indices is not None else tuple(range(len(frozen.grid)))
    unknown = [i for i in indices if not 0 <= i < len(frozen.grid)]
    if unknown:
        raise ValidationError(f"run_arm: grid_indices {unknown} outside the {len(frozen.grid)}-point grid")

    grid_results: list[RunResult] = []
    for index in indices:
        result = train_one(
            corpus, arm=arm, grid_index=index, model_seed=0,
            training_examples=training, dev_examples=dev, cache=cache, checkpoint_dir=checkpoint_dir,
            frozen=frozen, rung_steps=rung_steps,
        )
        grid_results.append(result)
        if on_result:
            on_result(result)

    winner = select_winner(grid_results)
    seed_results = [winner]
    for seed in config.MODEL_SEEDS[1:]:
        result = train_one(
            corpus, arm=arm, grid_index=winner.grid_index, model_seed=seed,
            training_examples=training, dev_examples=dev, cache=cache, checkpoint_dir=checkpoint_dir,
            frozen=frozen, rung_steps=rung_steps,
        )
        seed_results.append(result)
        if on_result:
            on_result(result)

    return {
        "arm": arm,
        "grid": [asdict(r) for r in grid_results],
        "winning_grid_index": winner.grid_index,
        "winning_grid_point": asdict(config.FrozenConfig().grid[winner.grid_index]),
        "checkpoints": [asdict(r) for r in seed_results],
    }


ARMS: tuple[str, ...] = ("global", "event_only", "local_window")

# Rock 4 (`PLAN.md`, wave 4.1): `binary_classifier` is trainable --
# `ctebm train --arms binary_classifier` must work -- but it is deliberately
# absent from `ARMS`. `ARMS` is `run_all`'s *default* arm set (a plain
# `ctebm train` with no `--arms`) and PROTOCOL.md:784's three arms sharing
# §4.6's grid; the classifier is neither of those, so it stays out of `ARMS`
# and `_validate_arms` checks against this wider vocabulary instead. It is
# also never added to `evaluation.DECLARED_ARMS` (a file this task does not
# touch): `DETECTION_COLUMNS` requires `mean_energy_pos`/`mean_energy_neg`,
# which a logit head cannot honestly fill (`docs/rock4-registry-decision.md`
# §3) -- its scores belong to `results/baselines.csv` only.
#
# **`margin` is inert for this arm, on purpose, and that is a visible
# artefact, not a bug.** `config.GRID` is `lr x wd x margin`, 8 points,
# frozen identically for every arm (`PROTOCOL.md:801`: "every arm runs all 8
# configurations... selecting a different number per arm would silently
# advantage whichever arm got more attempts"). `classifier_bce_loss` has no
# margin parameter -- a BCE head has nothing for a margin to bound -- so the
# 8 grid points collapse to 4 *effective* configurations for this arm alone:
# any two grid indices that share `(learning_rate, weight_decay)` and differ
# only in `margin` train to bit-identical results (same seed, same data
# order, same loss value at every step). `select_winner`'s tie-break
# (`config.tie_break_key`: learning rate ascending, then weight decay, then
# margin) already resolves the resulting ties deterministically with no
# extra code -- the lower-margin duplicate wins -- so a reader who sees four
# pairs of identical `best_dev_accuracy` values in this arm's grid results
# is seeing this inertia, not a defect. Running all 8 anyway, rather than 4,
# is the protocol-compliant choice (§4.6 above), not an oversight.
TRAINABLE_ARMS: tuple[str, ...] = ARMS + ("binary_classifier",)


def _validate_arms(arms: tuple[str, ...]) -> None:
    invalid = [a for a in arms if a not in TRAINABLE_ARMS]
    if invalid:
        raise ValidationError(f"run_all: unknown arm(s) {invalid}; valid arms are {TRAINABLE_ARMS}")


def _merge_training_runs(existing: dict, record: dict) -> dict:
    """Overlay a freshly-produced `record` onto `existing` (`out`'s prior
    contents, or `{}` if `out` did not exist yet).

    Every top-level field outside `arms` takes `record`'s value whenever
    `record` sets one -- `run_all` always sets `preflight`/`arms`/`runs`, and
    `moments` once its loop finishes -- and otherwise falls through from
    `existing`, so a field this version of `run_all` does not itself produce
    (e.g. one a human added by hand) is never dropped.

    `arms` is merged one level deeper instead of taken wholesale: only the
    arm keys THIS call trained (`record["arms"]`) replace their entry; every
    other arm already in `existing["arms"]` -- e.g. `global`/`event_only`
    when this call trains only `local_window` -- passes through unchanged.
    Without this, retraining a subset of arms would silently amputate the
    others' registry entries and break `evaluation._load_checkpoints`.

    `runs` -- the flat chronological log -- gets the same treatment for the
    same reason, keyed by each entry's own `arm`: entries belonging to an arm
    this call retrained are dropped and replaced, entries belonging to any
    other arm are kept. Taking `record`'s list wholesale would discard the
    twenty existing run records the moment a third arm was trained. Nothing
    reads this list back today, which is not a reason to destroy it: it is a
    provenance record in a git-tracked file, and filtering by arm also keeps
    it from growing without bound when one arm is retrained repeatedly.
    """
    merged = {**existing, **record}
    merged["arms"] = {**existing.get("arms", {}), **record.get("arms", {})}
    if "runs" in record:
        retrained = set(record.get("arms", {})) | {e["arm"] for e in record["runs"] if "arm" in e}
        kept = [e for e in existing.get("runs", []) if e.get("arm") not in retrained]
        merged["runs"] = kept + record["runs"]
    return merged


def run_all(
    corpus: FrozenCorpus | None = None,
    *,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    out: Path = RUNS_PATH,
    frozen: config.FrozenConfig | None = None,
    rung_steps: tuple[int, ...] = (),
    arms: tuple[str, ...] | None = None,
) -> dict:
    """The full Rock 3 training programme: every arm in `arms` (default: all
    three -- `ARMS`), grid then seeds.

    Written to disk after **every** run rather than at the end, so a crash six
    hours in leaves the completed runs recoverable instead of discarding them.
    Training a subset of `arms` merges onto whatever `out` already contains
    (`_merge_training_runs`) instead of overwriting it, so retraining e.g.
    `local_window` alone cannot amputate `global`/`event_only`'s entries.
    """
    arms = arms if arms is not None else ARMS
    _validate_arms(arms)

    torch.set_num_threads(config.TORCH_THREADS)
    corpus = corpus if corpus is not None else dataset.load_corpus()
    training = pairs.build_training_pairs(corpus, FIT)
    dev = dev_subsample(corpus)
    cache = FeatureCache(corpus)

    existing = json.loads(out.read_text()) if out.exists() else {}
    # `frozen` must reach preflight too: its whole value is that the config hash
    # it records is the one the checkpoints will carry, so a non-default budget
    # reporting the default's hash would make this file misdescribe its own run.
    record: dict = {"preflight": preflight(corpus, frozen=frozen), "arms": {}, "runs": []}
    out.parent.mkdir(parents=True, exist_ok=True)

    def flush(result: RunResult) -> None:
        record["runs"].append(asdict(result))
        out.write_text(json.dumps(_merge_training_runs(existing, record), indent=2, sort_keys=True) + "\n")
        print(
            f"[{time.strftime('%H:%M:%S')}] {result.arm:11s} g{result.grid_index} s{result.model_seed} "
            f"dev={result.best_dev_accuracy:.4f}@{result.best_step} loss={result.final_loss:.4f} "
            f"{result.wall_seconds:.0f}s",
            flush=True,
        )

    for arm in arms:
        record["arms"][arm] = run_arm(
            corpus, arm, training=training, dev=dev, cache=cache,
            checkpoint_dir=checkpoint_dir, on_result=flush, frozen=frozen, rung_steps=rung_steps,
        )
        out.write_text(json.dumps(_merge_training_runs(existing, record), indent=2, sort_keys=True) + "\n")

    record["moments"] = json.loads(MOMENTS_PATH.read_text()) if MOMENTS_PATH.exists() else {}
    record = _merge_training_runs(existing, record)
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def preflight(corpus: FrozenCorpus | None = None, frozen: config.FrozenConfig | None = None) -> dict:
    """Everything checkable without taking an optimiser step (R3.3a).

    Produces no checkpoint and does not cross M4 -- that is the whole point:
    the run can be validated, and its provenance written, before the
    irreversible moment.

    `frozen` must be the same config the run will use: preflight's whole value is
    that the hash it reports is the one the checkpoints will carry, and a
    non-default budget reporting the default's hash would misdescribe the run at
    the exact moment the report is consulted.
    """
    corpus = corpus if corpus is not None else dataset.load_corpus()
    frozen = frozen if frozen is not None else config.FrozenConfig()
    commit = m3_commit()
    head = _git("rev-parse", "HEAD")

    training = pairs.build_training_pairs(corpus, FIT)
    dev = dev_subsample(corpus)
    assert_no_heldout(list(training), corpus, {FIT})
    assert_no_heldout(list(dev), corpus, {DEV})

    global_params = EnergyModel(arm="global").num_parameters()
    control_params = EnergyModel(arm="event_only").num_parameters()
    local_params = EnergyModel(arm="local_window").num_parameters()
    config.assert_within_parameter_limit(global_params)
    ratio = config.assert_capacity_matched(global_params, control_params)
    if local_params != global_params:
        raise ValidationError(
            f"local-window arm has {local_params} parameters against the global arm's {global_params}; "
            f"PROTOCOL.md §4.3 requires them identical"
        )

    heldout = {r.fsm_hash for r in corpus.roots_for_tuning_split("test_structural")}
    train_roots = {e.fsm_hash for e in training}
    if train_roots & heldout:
        raise ValidationError(f"{len(train_roots & heldout)} training root(s) are in the held-out split")

    return {
        "m3_commit": commit,
        "m3_timestamp": m3_timestamp(),
        "head_commit": head,
        "head_descends_from_m3": _is_ancestor(commit, head),
        "config_hash": frozen.config_hash(),
        "grid_points": len(frozen.grid),
        "budget_steps": frozen.training_budget_steps,
        "batch_size": frozen.batch_size,
        "model_dtype": frozen.model_dtype,
        "training_pairs": len(training),
        "training_roots": len(train_roots),
        "dev_pairs": len(dev),
        "dev_roots": len({e.fsm_hash for e in dev}),
        "heldout_examples_read": 0,
        "train_heldout_root_intersection": 0,
        "parameters": {
            "global": global_params,
            "event_only": control_params,
            "local_window": local_params,
            "ratio_event_only_over_global": round(ratio, 6),
        },
        "checkpoints_created": 0,
    }

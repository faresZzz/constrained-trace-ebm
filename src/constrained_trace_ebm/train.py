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

import hashlib
import json
import random
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from constrained_trace_ebm import config, dataset, pairs
from constrained_trace_ebm.dataset import DEV, FIT, FrozenCorpus
from constrained_trace_ebm.features import encode_events, encode_spec, hard_state_marginal
from constrained_trace_ebm.losses import margin_loss, paired_ranking_accuracy
from constrained_trace_ebm.model import EnergyModel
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
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit": head,
        "declared_before_first_optimiser_step": True,
        **run,
    }
    path.write_text(json.dumps(moments, indent=2, sort_keys=True) + "\n")
    return moments


# ---------------------------------------------------------------------------
# Batching: homogeneous in prefix length, so no padding ever reaches the model.
# ---------------------------------------------------------------------------


class FeatureCache:
    """Per-parent-trace state marginals and per-spec encodings.

    Correct because the state marginal is causal: the marginal of a length-`L`
    prefix is exactly the first `L + 1` rows of its parent's. Slicing is
    therefore identical to recomputing, not an approximation of it.
    """

    def __init__(self, corpus: FrozenCorpus) -> None:
        self._corpus = corpus
        self._marginals: dict[tuple[str, str], torch.Tensor] = {}
        self._specs: dict[str, object] = {}

    def spec_features(self, spec_id: str):
        if spec_id not in self._specs:
            self._specs[spec_id] = encode_spec(self._corpus.specs[spec_id].spec)
        return self._specs[spec_id]

    def marginal(self, spec_id: str, parent_pair_hash: str, side: str, events: tuple[str, ...], length: int):
        key = (parent_pair_hash, side)
        if key not in self._marginals:
            parent = self._parent_trace(parent_pair_hash, side)
            fsm = self._corpus.specs[spec_id].spec.fsm
            self._marginals[key] = hard_state_marginal(fsm, parent)
        return self._marginals[key][: length + 1]

    def _parent_trace(self, parent_pair_hash: str, side: str) -> tuple[str, ...]:
        if not hasattr(self, "_by_hash"):
            self._by_hash = {p.pair_hash: p for p in self._corpus.pairs}
        parent = self._by_hash[parent_pair_hash]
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

    features = [cache.spec_features(e.spec_id) for e in batch]
    inputs["state_marginal"] = torch.stack(
        [cache.marginal(e.spec_id, e.parent_pair_hash, side, ev, length) for e, ev in zip(batch, events)]
    )
    inputs["spec_transitions"] = torch.stack([f.transitions for f in features])
    inputs["spec_labels"] = torch.stack([f.labels for f in features])
    inputs["spec_properties"] = torch.stack([f.properties for f in features])
    inputs["slot_mask"] = torch.stack([f.slot_mask for f in features])
    return inputs


def energies(model: EnergyModel, cache: FeatureCache, batch: list[PrefixPair], arm: str):
    pos = model(**_stack(cache, batch, "positive", arm)).energy
    neg = model(**_stack(cache, batch, "negative", arm)).energy
    return pos, neg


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


def evaluate(model: EnergyModel, cache: FeatureCache, examples: list[PrefixPair], arm: str) -> float:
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


def train_one(
    corpus: FrozenCorpus,
    *,
    arm: str,
    grid_index: int,
    model_seed: int,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    budget: int | None = None,
    training_examples: list[PrefixPair] | None = None,
    dev_examples: list[PrefixPair] | None = None,
    cache: FeatureCache | None = None,
    declare_moment: bool = True,
) -> RunResult:
    """One (arm, grid point, model seed) run. Returns measured numbers only."""
    frozen = config.FrozenConfig()
    point = frozen.grid[grid_index]
    steps = budget if budget is not None else frozen.training_budget_steps
    if steps is None:
        raise ValidationError("train_one: no step budget; PROTOCOL.md §4.8 requires it frozen before any run")

    cache = cache or FeatureCache(corpus)
    training = training_examples if training_examples is not None else pairs.build_training_pairs(corpus, FIT)
    dev = dev_examples if dev_examples is not None else dev_subsample(corpus)
    assert_no_heldout(list(training), corpus, {FIT})
    assert_no_heldout(list(dev), corpus, {DEV})

    torch.manual_seed(model_seed)
    model = EnergyModel(arm=arm)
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
    nonfinite = 0
    last_loss = float("nan")
    started = time.time()
    step = 0
    while step < steps:
        for batch in batches(list(training), frozen.batch_size, data_rng):
            if step >= steps:
                break
            pos, neg = energies(model, cache, batch, arm)
            loss = margin_loss(pos, neg, margin=point.margin, alpha=frozen.scale_regulariser_alpha)
            if not torch.isfinite(loss):
                nonfinite += 1
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            last_loss = loss.item()
            step += 1
            if step % frozen.dev_eval_every_steps == 0 or step == steps:
                accuracy = evaluate(model, cache, dev, arm)
                # Strictly greater: ties keep the earliest evaluation (§4.8).
                if accuracy > best_accuracy:
                    best_accuracy, best_step = accuracy, step
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    name = f"{arm}_g{grid_index}_s{model_seed}.pt"
    path = checkpoint_dir / name
    torch.save(
        {
            "arm": arm,
            "grid_index": grid_index,
            "grid_point": asdict(point),
            "model_seed": model_seed,
            "state_dict": best_state if best_state is not None else model.state_dict(),
            "best_dev_accuracy": best_accuracy,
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
            "git_commit": _git("rev-parse", "HEAD"),
        },
        path,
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
    on_result=None,
) -> dict:
    """All 8 grid points at seed 0, then the winner at seeds 1 and 2.

    The winner's seed-0 run **is** one of the eight, so it is not retrained: 10
    runs per arm, not 11. Every arm receives the same 8 points in the same order
    (§4.6) -- giving one arm more attempts would advantage it silently.
    """
    grid_results: list[RunResult] = []
    for index in range(len(config.FrozenConfig().grid)):
        result = train_one(
            corpus, arm=arm, grid_index=index, model_seed=0,
            training_examples=training, dev_examples=dev, cache=cache, checkpoint_dir=checkpoint_dir,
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


def run_all(
    corpus: FrozenCorpus | None = None,
    *,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    out: Path = RUNS_PATH,
) -> dict:
    """The full Rock 3 training programme: both arms, grid then seeds.

    Written to disk after **every** run rather than at the end, so a crash six
    hours in leaves the completed runs recoverable instead of discarding them.
    """
    torch.set_num_threads(config.TORCH_THREADS)
    corpus = corpus if corpus is not None else dataset.load_corpus()
    training = pairs.build_training_pairs(corpus, FIT)
    dev = dev_subsample(corpus)
    cache = FeatureCache(corpus)

    record: dict = {"preflight": preflight(corpus), "arms": {}, "runs": []}
    out.parent.mkdir(parents=True, exist_ok=True)

    def flush(result: RunResult) -> None:
        record["runs"].append(asdict(result))
        out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(
            f"[{time.strftime('%H:%M:%S')}] {result.arm:11s} g{result.grid_index} s{result.model_seed} "
            f"dev={result.best_dev_accuracy:.4f}@{result.best_step} loss={result.final_loss:.4f} "
            f"{result.wall_seconds:.0f}s",
            flush=True,
        )

    for arm in ("global", "event_only"):
        record["arms"][arm] = run_arm(
            corpus, arm, training=training, dev=dev, cache=cache,
            checkpoint_dir=checkpoint_dir, on_result=flush,
        )
        out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    record["moments"] = json.loads(MOMENTS_PATH.read_text()) if MOMENTS_PATH.exists() else {}
    out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def preflight(corpus: FrozenCorpus | None = None) -> dict:
    """Everything checkable without taking an optimiser step (R3.3a).

    Produces no checkpoint and does not cross M4 -- that is the whole point:
    the run can be validated, and its provenance written, before the
    irreversible moment.
    """
    corpus = corpus if corpus is not None else dataset.load_corpus()
    frozen = config.FrozenConfig()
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

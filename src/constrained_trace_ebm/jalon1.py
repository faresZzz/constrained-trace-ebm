"""Jalon 1: assemble the training data and run one model (pilot or full run).

    python -m constrained_trace_ebm.jalon1 build-e  <corpus_dir> <out.json>
    python -m constrained_trace_ebm.jalon1 levels   <option_e.json> <out.json>
    python -m constrained_trace_ebm.jalon1 train    <corpus_dir> <option_e.json> <arm> <steps> <out_dir> [seed [precision [device]]]
    python -m constrained_trace_ebm.jalon1 evaluate <corpus_dir> <option_e.json> <checkpoint.pt> <out_dir> [split]
    python -m constrained_trace_ebm.jalon1 evaluate-part <corpus_dir> <option_e.json> <checkpoint.pt> <out_dir> <split> <index> <count>
    python -m constrained_trace_ebm.jalon1 merge    <option_e.json> <checkpoint.pt> <out_dir> <split> <count>
    python -m constrained_trace_ebm.jalon1 combine  <option_e.json> <out_dir> [split]

Training examples: the corpus fit prefixes of tiers t1 and t2 whose rule has a
seen deadline, plus the option-E pairs of the fit registry (two rules and same
delay). Checkpoint selection on dev uses the same construction on dev, at seen
deadlines only (docs/jalon1/JOURNAL.md, step 3).
"""

from __future__ import annotations

import json
import os
import random
import resource
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from constrained_trace_ebm import bascule, config, option_e, pairs, train
from constrained_trace_ebm.dataset import (
    DEV,
    FIT,
    TEST_STRUCTURAL,
    FrozenCorpus,
    load_corpus,
)

SEED = 20261116  # option-E sampling and pair drawing, fixed once (R9)
N_FIT, N_EVAL = 12, 4  # traces per (cell, horizon, k*): journal, step 3
DEV_PAIRS = 2048


def _seen_rule(corpus: FrozenCorpus, example) -> bool:
    respond, _ = option_e.split_rule(corpus.specs[example.spec_id].spec)
    return respond.k not in option_e.HELD_OUT_DELAYS


def examples(corpus: FrozenCorpus, rows: list[dict], split: str) -> list:
    """T1/T2 prefixes at seen deadlines and option-E pairs, for `split` (fit, or dev for selection)."""
    corpus_pairs = [p for p in pairs.build_training_pairs(corpus, split)
                    if p.tier in ("t1", "t2") and _seen_rule(corpus, p)]
    registry = "fit" if split == FIT else "main"
    mine = [r for r in rows if r["split"] == split and r["registry"] == registry]
    rng = random.Random(SEED)
    return corpus_pairs + option_e.two_rule_pairs(corpus, mine) + option_e.same_delay_pairs(corpus, mine, rng)


def dev_slice(dev: list, size: int = DEV_PAIRS) -> list:
    """Deterministic, stratified by tier: the same slice for every model and seed."""
    tiers = sorted({e.tier for e in dev})
    out = []
    for tier in tiers:
        group = sorted((e for e in dev if e.tier == tier), key=lambda e: (e.parent_pair_hash, e.length))
        out.extend(group[: size // len(tiers)])
    return out


PROGRESS_EVERY = 50  # steps between two progress lines (loss, energies, margin met, gradient norm)
RUNG_EVERY = 3000  # best-so-far checkpoints kept along the run, for the analysis of the training dynamics


class Diverged(RuntimeError):
    """Raised by the progress guard: the run stops early instead of burning its budget."""


def progress_guard(path: Path, limit: float = 1e3, patience: int = 3):
    """Writes every progress and dev line to `path` (JSON lines, flushed) and to stdout; stops the run when
    the mean loss stays above `limit` for `patience` windows in a row (the diverged pilot reached 46 107;
    a healthy M2 spike on 17/11 was 42.5 for one step) or when any loss is not finite."""
    state = {"high": 0}
    out = path.open("a")

    def log(point: dict) -> None:
        line = json.dumps({"time": round(time.time(), 1), "kind": point.get("kind", "dev"), **point})
        out.write(line + "\n")
        out.flush()
        print(line, flush=True)
        if point.get("kind") != "progress":
            return
        state["high"] = state["high"] + 1 if point["loss_mean"] > limit else 0
        if point["nonfinite_total"] > 0 or state["high"] >= patience:
            out.write(json.dumps({**point, "kind": "diverged"}) + "\n")
            out.flush()
            raise Diverged(f"stopped at step {point['step']}: {point}")

    return log


def run(corpus_dir: Path, option_e_path: Path, arm: str, steps: int, out_dir: Path, seed: int = 0,
        precision: str = "float64", device: str = "cpu", rung_every: int = RUNG_EVERY) -> dict:
    if arm in train.M3_ARMS:
        if precision != "float64" or device != "cpu":
            raise ValueError("R1 M3 training requires float64 on CPU")
        from constrained_trace_ebm import jalon1_r1
        return jalon1_r1.run(corpus_dir, option_e_path, arm, steps, out_dir, seed)
    corpus = load_corpus(corpus_dir)
    rows = json.loads(option_e_path.read_text())["traces"]
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    fit, dev = examples(corpus, rows, FIT), dev_slice(examples(corpus, rows, DEV))
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    cache.warm(fit + dev)
    prepared = time.time() - started
    point = 0  # grid point 0 (lr 3e-4, wd 0, margin 0.5) for the pilot; the full run chooses on dev
    result = train.train_one(
        corpus, arm=arm, grid_index=point, model_seed=seed, checkpoint_dir=out_dir, budget=steps,
        frozen=config.FrozenConfig(dev_eval_every_steps=min(250, steps)),
        training_examples=fit, dev_examples=dev, cache=cache, declare_moment=False,
        precision=precision, device=device, progress_every=PROGRESS_EVERY,
        log=progress_guard(out_dir / f"progress_{arm}_s{seed}.jsonl"),
        rung_steps=tuple(range(rung_every, steps, rung_every)),
    )
    report = {
        "arm": arm, "steps": steps, "seed": seed, "precision": precision, "device": device, "n_train": len(fit), "n_dev": len(dev),
        "prepare_seconds": round(prepared, 1), "train_seconds": round(result.wall_seconds, 1),
        "seconds_per_step": round(result.wall_seconds / steps, 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),  # bytes on macOS
        "best_dev_accuracy": result.best_dev_accuracy, "best_step": result.best_step,
        "final_loss": result.final_loss, "nonfinite_losses": result.nonfinite_losses,
        "dev_curve": list(result.dev_curve),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{arm}_s{seed}_{steps}.json").write_text(json.dumps(report, indent=1))
    return report


def levels(option_e_path: Path) -> dict:
    """Step 4 of the protocol on the built registries: the energy by hand must score 1, a k-blind
    energy 0, and the best delay-only verdict its computed level (1/5; 1/2 on k* 7 or 8)."""
    rows = json.loads(option_e_path.read_text())["traces"]
    fit = [r for r in rows if r["registry"] == "fit"]
    hand = bascule.hand_energy(lambda r: r["k_star"])
    theta = bascule.threshold(bascule.table(hand, fit, option_e.SEEN_DELAYS),
                              bascule.truth([r["k_star"] for r in fit], option_e.SEEN_DELAYS))
    out = {"theta_hand": theta}
    grids = {"main": option_e.GRID_MAIN, "extra": option_e.GRID_EXTRA, "end": option_e.GRID_MAIN}
    for split in (DEV, TEST_STRUCTURAL):
        for name, grid in grids.items():
            mine = [r for r in rows if r["split"] == split and r["registry"] == name]
            if split == TEST_STRUCTURAL:  # quarantine: counts only, no measure (read once, at the end)
                out[f"{split}/{name}"] = {"n_traces": len(mine), "machines": len({r["fsm_hash"] for r in mine})}
                continue
            k_stars = [r["k_star"] for r in mine]
            blind = bascule.per_trace(bascule.table(lambda r, k: 1.0, mine, grid), 0.5, k_stars, grid)["right"]
            out[f"{split}/{name}"] = {
                "hand": bascule.report(bascule.table(hand, mine, grid), theta, mine, grid),
                "blind_right": float(blind.mean()),
            }
    return out


# ---------------------------------------------------------------------------
# Step 7: evaluation of one trained run, then the three seeds of every arm.
# ---------------------------------------------------------------------------

REGISTRIES = {"main": option_e.GRID_MAIN, "extra": option_e.GRID_EXTRA, "end": option_e.GRID_MAIN}
ARMS = ("global", "c0", "c1p", "c2", "m2_number", "m2_marks") + train.M3_ARMS  # "global" is M1
TEST_LOCK = "test_structural_read.json"


def registry_rows(rows: list[dict], split: str, name: str) -> list[dict]:
    """A registry in the file's own order: every run of every arm sees the same traces in the same order."""
    return [r for r in rows if r["split"] == split and r["registry"] == name]


def evaluate_tables(table_fn: Callable[[list[dict], Sequence[int]], np.ndarray], rows: list[dict],
                    split: str = DEV) -> tuple[dict, dict[str, np.ndarray]]:
    """Threshold on fit at seen deadlines, frozen, then every registry of `split` (protocol, step 7)."""
    fit = registry_rows(rows, FIT, "fit")
    energy_fit = table_fn(fit, option_e.SEEN_DELAYS)
    labels = bascule.truth([r["k_star"] for r in fit], option_e.SEEN_DELAYS)
    theta = bascule.threshold(energy_fit, labels)
    v = bascule.verdicts(energy_fit, theta)
    summary = {"theta": theta, "fit_balanced_accuracy": float(((v[labels == 1] == 1).mean() + (v[labels == 0] == 0).mean()) / 2),
               "split": split, "registries": {}}
    arrays = {"fit": energy_fit}
    for name, grid in REGISTRIES.items():
        mine = registry_rows(rows, split, name)
        energy = table_fn(mine, grid)
        k_stars = [r["k_star"] for r in mine]
        summary["registries"][name] = bascule.report(energy, theta, mine, grid)
        summary["registries"][name]["right_per_trace"] = bascule.per_trace(energy, theta, k_stars, grid)["right"].astype(int).tolist()
        arrays[name] = energy
    return summary, arrays


def detection_scores(model, cache, corpus: FrozenCorpus, arm: str, split: str,
                     part: tuple[int, int] = (0, 1)) -> dict[str, tuple[list, list]]:
    """Energies (valid, wrong) per corpus tier on the corpus pairs of `split`; `part` as in `bascule.model_table`."""
    index, count = part
    scores: dict[str, tuple[list, list]] = {}
    model.eval()
    with torch.no_grad():
        for batch in train.batches(pairs.build_training_pairs(corpus, split), config.BATCH_SIZE, rng=None)[index::count]:
            pos, neg = train.energies(model, cache, batch, arm)
            for example, p, n in zip(batch, pos.tolist(), neg.tolist()):
                scores.setdefault(example.tier, ([], []))[0].append(p)
                scores[example.tier][1].append(n)
    return scores


def detection(model, cache, corpus: FrozenCorpus, arm: str, split: str) -> dict[str, float]:
    """Measure 6: AUROC per kind of fault (corpus tier) on the corpus pairs of `split`."""
    scores = detection_scores(model, cache, corpus, arm, split)
    return {tier: bascule.auroc(p, n) for tier, (p, n) in sorted(scores.items())}


CONTROL_SUFFIXES = ("_blind", "_khid", "_eq")  # R1: the learned controls of an M3 size


def read_once(lock: Path, arm: str, seed: int) -> None:
    """test_structural is read for one model only, each seed once (protocol, « La porte »).

    R1: the three clauses of the chosen M3 size are read beside its own controls (« compter » needs the rule-blind
    control, the citation needs the equality ceiling). A control of the chosen size is read once per seed, only
    after the model itself for that seed, and never as the first read: nothing is chosen from the controls."""
    state = json.loads(lock.read_text()) if lock.exists() else None
    if state is None:
        if arm.endswith(CONTROL_SUFFIXES):
            raise SystemExit(f"test_structural: a control ({arm}) cannot be the first read")
        state = {"arm": arm, "seeds": []}
    chosen = state["arm"]
    if arm == chosen:
        seeds = state["seeds"]
    elif chosen in train.M3_ARMS and arm in {chosen + s for s in CONTROL_SUFFIXES} and seed in state["seeds"]:
        seeds = state.setdefault("controls", {}).setdefault(arm, [])
    else:
        raise SystemExit(f"test_structural already read ({state}); refusing {arm} seed {seed}")
    if seed in seeds:
        raise SystemExit(f"test_structural already read ({state}); refusing {arm} seed {seed}")
    seeds.append(seed)
    lock.write_text(json.dumps(state))


def _load(corpus_dir: Path, option_e_path: Path, checkpoint: Path):
    payload = torch.load(checkpoint, weights_only=False, map_location="cpu")  # float64 on the CPU, wherever it trained
    corpus = load_corpus(corpus_dir)
    rows = json.loads(option_e_path.read_text())["traces"]
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    model = train._build_model(payload["arm"])
    model.load_state_dict(payload["state_dict"])
    return payload, corpus, rows, cache, model


def _check_split(split: str) -> None:
    if split not in (DEV, TEST_STRUCTURAL):
        raise SystemExit(f"evaluate: split {split!r} is neither dev nor test_structural")


def _write(summary: dict, arrays: dict, payload: dict, checkpoint: Path, out_dir: Path, split: str, seconds: float) -> dict:
    arm, seed = payload["arm"], payload["model_seed"]
    summary.update({"arm": arm, "seed": seed, "checkpoint": str(checkpoint), "best_step": payload["best_step"],
                    "best_dev_accuracy": payload["best_dev_accuracy"], "seconds": round(seconds, 1)})
    stem = out_dir / f"eval_{split}_{arm}_s{seed}"
    stem.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    return summary


def evaluate(corpus_dir: Path, option_e_path: Path, checkpoint: Path, out_dir: Path, split: str = DEV) -> dict:
    _check_split(split)
    payload, corpus, rows, cache, model = _load(corpus_dir, option_e_path, checkpoint)
    arm = payload["arm"]
    out_dir.mkdir(parents=True, exist_ok=True)
    if split == TEST_STRUCTURAL:
        read_once(out_dir / TEST_LOCK, arm, payload["model_seed"])
    started = time.time()
    summary, arrays = evaluate_tables(
        lambda mine, grid: bascule.model_table(model, cache, corpus, mine, grid, arm), rows, split)
    summary["auroc"] = detection(model, cache, corpus, arm, split)
    return _write(summary, arrays, payload, checkpoint, out_dir, split, time.time() - started)


# One evaluation cut into parts, so that many processes share it (a server with more cores than evaluations).
# Each part computes every batch whose number is its index modulo the count, for every table and for the
# detection pairs; `merge` checks that the parts cover every cell once and writes what `evaluate` writes.

def part_path(out_dir: Path, split: str, arm: str, seed: int, index: int, count: int) -> Path:
    return out_dir / f"part_{split}_{arm}_s{seed}_{index}of{count}.npz"


def evaluate_part(corpus_dir: Path, option_e_path: Path, checkpoint: Path, out_dir: Path, split: str,
                  index: int, count: int) -> Path:
    _check_split(split)
    if split == TEST_STRUCTURAL:
        raise SystemExit("evaluate-part: test_structural is read in one piece (read_once)")
    if not 0 <= index < count:
        raise SystemExit(f"evaluate-part: index {index} not in 0..{count - 1}")
    payload, corpus, rows, cache, model = _load(corpus_dir, option_e_path, checkpoint)
    arm, seed = payload["arm"], payload["model_seed"]
    started = time.time()
    arrays = {"table_fit": bascule.model_table(model, cache, corpus, registry_rows(rows, FIT, "fit"),
                                               option_e.SEEN_DELAYS, arm, part=(index, count))}
    for name, grid in REGISTRIES.items():
        arrays[f"table_{name}"] = bascule.model_table(model, cache, corpus, registry_rows(rows, split, name), grid,
                                                      arm, part=(index, count))
    for tier, (pos, neg) in detection_scores(model, cache, corpus, arm, split, (index, count)).items():
        arrays[f"det_{tier}_pos"], arrays[f"det_{tier}_neg"] = np.array(pos), np.array(neg)
    arrays["seconds"] = np.array(time.time() - started)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = part_path(out_dir, split, arm, seed, index, count)
    tmp = path.with_name(path.stem + ".tmp.npz")  # a stopped process leaves no part that looks finished
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    return path


def merge(option_e_path: Path, checkpoint: Path, out_dir: Path, split: str, count: int) -> dict:
    payload = torch.load(checkpoint, weights_only=False, map_location="cpu")
    arm, seed = payload["arm"], payload["model_seed"]
    paths = [part_path(out_dir, split, arm, seed, i, count) for i in range(count)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"merge: missing parts {missing}")
    parts = [dict(np.load(p)) for p in paths]
    tables = {key[len("table_"):]: bascule.merge_parts([part[key] for part in parts])
              for key in parts[0] if key.startswith("table_")}
    rows = json.loads(option_e_path.read_text())["traces"]

    def table_fn(mine: list[dict], grid: Sequence[int]) -> np.ndarray:
        table = tables[mine[0]["registry"]]
        if table.shape != (len(mine), len(grid)):
            raise ValueError(f"merge: {mine[0]['registry']} table {table.shape}, expected {(len(mine), len(grid))}")
        return table

    summary, arrays = evaluate_tables(table_fn, rows, split)
    tiers = sorted({key[len("det_"):-len("_pos")] for part in parts for key in part
                    if key.startswith("det_") and key.endswith("_pos")})  # tier names may hold "_"
    summary["auroc"] = {t: bascule.auroc(np.concatenate([p[f"det_{t}_pos"] for p in parts if f"det_{t}_pos" in p]),
                                         np.concatenate([p[f"det_{t}_neg"] for p in parts if f"det_{t}_neg" in p]))
                        for t in tiers}
    summary["parts"] = count
    out = _write(summary, arrays, payload, checkpoint, out_dir, split, sum(float(p["seconds"]) for p in parts))
    for path in paths:
        path.unlink()
    return out


def combine(option_e_path: Path, out_dir: Path, split: str = DEV) -> dict:
    """Every arm with its seeds averaged per trace, the gate on main, and the paired comparisons."""
    rows = json.loads(option_e_path.read_text())["traces"]
    runs: dict[str, list[dict]] = {}
    for path in sorted(out_dir.glob(f"eval_{split}_*_s*.json")):
        run = json.loads(path.read_text())
        runs.setdefault(run["arm"], []).append(run)
    out: dict = {"split": split, "arms": {}, "paired": {}}
    rights: dict[str, dict[str, np.ndarray]] = {}
    for arm, seeds in sorted(runs.items()):
        seeds.sort(key=lambda r: r["seed"])
        entry = {"seeds": [r["seed"] for r in seeds], "theta": [r["theta"] for r in seeds], "registries": {},
                 "auroc": {t: float(np.mean([r["auroc"][t] for r in seeds])) for t in seeds[0]["auroc"]}}
        rights[arm] = {}
        for name in REGISTRIES:
            mine = registry_rows(rows, split, name)
            per_seed = [r["registries"][name]["right_per_trace"] for r in seeds]
            if any(len(x) != len(mine) for x in per_seed):
                raise ValueError(f"combine: {arm} {name} does not match the registry of {option_e_path}")
            entry["registries"][name] = bascule.combined(per_seed, mine)
            rights[arm][name] = bascule.seed_mean(per_seed)
        entry["gate"] = bascule.gate(entry["registries"]["main"])
        out["arms"][arm] = entry
    main = registry_rows(rows, split, "main")
    c1 = bascule.delay_only_right([r["k_star"] for r in main], option_e.GRID_MAIN).astype(float)
    for arm in rights:
        out["paired"][f"{arm} - C1"] = bascule.paired(rights[arm]["main"], c1, main)
    for a, b in (("m2_number", "m2_marks"), ("global", "m2_number"), ("global", "m2_marks")):
        if a in rights and b in rights:
            out["paired"][f"{a} - {b}"] = bascule.paired(rights[a]["main"], rights[b]["main"], main)
    (out_dir / f"combined_{split}.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str]) -> None:
    if argv[0] == "build-e":
        corpus = load_corpus(Path(argv[1]))
        started = time.time()
        result = option_e.build(corpus, SEED, n_fit=N_FIT, n_eval=N_EVAL)
        result["seconds"] = round(time.time() - started, 1)
        option_e.write(result, Path(argv[2]))
        print(json.dumps(result["counts"], indent=1), len(result["traces"]), result["seconds"])
    elif argv[0] == "build-e-r1":  # R1: option_e.json unchanged + the fit_end stratum (build-e-r1 corpus old new)
        from constrained_trace_ebm import jalon1_r1
        result = jalon1_r1.build_r1(load_corpus(Path(argv[1])), json.loads(Path(argv[2]).read_text()))
        option_e.write(result, Path(argv[3]))
        print(json.dumps(result["counts"], indent=1), len(result["traces"]))
    elif argv[0] == "levels":
        result = levels(Path(argv[1]))
        Path(argv[2]).write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
    elif argv[0] == "train":
        seed = int(argv[6]) if len(argv) > 6 else 0
        precision = argv[7] if len(argv) > 7 else "float64"
        device = argv[8] if len(argv) > 8 else "cpu"
        rung_every = int(os.environ.get("CTE_RUNG_EVERY", RUNG_EVERY))  # a short smoke run checks its rungs too
        print(json.dumps(run(Path(argv[1]), Path(argv[2]), argv[3], int(argv[4]), Path(argv[5]), seed, precision, device,
                             rung_every), indent=1))
    elif argv[0] == "evaluate":
        split = argv[5] if len(argv) > 5 else DEV
        result = evaluate(Path(argv[1]), Path(argv[2]), Path(argv[3]), Path(argv[4]), split)
        print(json.dumps({k: v for k, v in result.items() if k != "registries"}, indent=1))
    elif argv[0] == "evaluate-part":
        print(evaluate_part(Path(argv[1]), Path(argv[2]), Path(argv[3]), Path(argv[4]), argv[5], int(argv[6]), int(argv[7])))
    elif argv[0] == "merge":
        result = merge(Path(argv[1]), Path(argv[2]), Path(argv[3]), argv[4], int(argv[5]))
        print(json.dumps({k: v for k, v in result.items() if k != "registries"}, indent=1))
    elif argv[0] == "combine":
        split = argv[3] if len(argv) > 3 else DEV
        print(json.dumps(combine(Path(argv[1]), Path(argv[2]), split), indent=1))
    elif argv[0] == "evaluate-links":  # R1: swapped-rule tables of one seed (dev only)
        from constrained_trace_ebm import jalon1_r1
        split = argv[5] if len(argv) > 5 else DEV
        print(jalon1_r1.evaluate_links(Path(argv[1]), Path(argv[2]), Path(argv[3]), Path(argv[4]), split))
    elif argv[0] == "combine-r1":  # R1: the three clauses from the files above
        from constrained_trace_ebm import jalon1_r1
        result = jalon1_r1.combine_r1(Path(argv[1]), Path(argv[2]), argv[3] if len(argv) > 3 else DEV)
        print(json.dumps({a: v["gate"] for a, v in result["arms"].items()} | {"kept": result["kept"]}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

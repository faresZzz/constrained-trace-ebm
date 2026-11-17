"""Jalon 1: assemble the training data and run one model (pilot or full run).

    python -m constrained_trace_ebm.jalon1 build-e  <corpus_dir> <out.json>
    python -m constrained_trace_ebm.jalon1 levels   <option_e.json> <out.json>
    python -m constrained_trace_ebm.jalon1 train    <corpus_dir> <option_e.json> <arm> <steps> <out_dir>

Training examples: the corpus fit prefixes of tiers t1 and t2 whose rule has a
seen deadline, plus the option-E pairs of the fit registry (two rules and same
delay). Checkpoint selection on dev uses the same construction on dev, at seen
deadlines only (docs/jalon1/JOURNAL.md, step 3).
"""

from __future__ import annotations

import json
import random
import resource
import sys
import time
from pathlib import Path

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


def run(corpus_dir: Path, option_e_path: Path, arm: str, steps: int, out_dir: Path, seed: int = 0) -> dict:
    corpus = load_corpus(corpus_dir)
    rows = json.loads(option_e_path.read_text())["traces"]
    started = time.time()
    fit, dev = examples(corpus, rows, FIT), dev_slice(examples(corpus, rows, DEV))
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    prepared = time.time() - started
    point = 0  # grid point 0 (lr 3e-4, wd 0, margin 0.5) for the pilot; the full run chooses on dev
    result = train.train_one(
        corpus, arm=arm, grid_index=point, model_seed=seed, checkpoint_dir=out_dir, budget=steps,
        frozen=config.FrozenConfig(dev_eval_every_steps=min(250, steps)),
        training_examples=fit, dev_examples=dev, cache=cache, declare_moment=False,
    )
    report = {
        "arm": arm, "steps": steps, "seed": seed, "n_train": len(fit), "n_dev": len(dev),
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


def main(argv: list[str]) -> None:
    if argv[0] == "build-e":
        corpus = load_corpus(Path(argv[1]))
        started = time.time()
        result = option_e.build(corpus, SEED, n_fit=N_FIT, n_eval=N_EVAL)
        result["seconds"] = round(time.time() - started, 1)
        option_e.write(result, Path(argv[2]))
        print(json.dumps(result["counts"], indent=1), len(result["traces"]), result["seconds"])
    elif argv[0] == "levels":
        result = levels(Path(argv[1]))
        Path(argv[2]).write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
    elif argv[0] == "train":
        print(json.dumps(run(Path(argv[1]), Path(argv[2]), argv[3], int(argv[4]), Path(argv[5])), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

"""Jalon 1 on Modal: the GPU measurement first (protocol step 6, again on a GPU), no Volume.

    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py            # prints the plan, launches NOTHING
    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py --go       # paid GPU: only with the author's go-ahead
    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py --mode curve --go   # learning curve, 2 x L40S
    ../least-action-wm/.venv/bin/modal run --detach scripts/modal_jalon1.py --mode full --steps N --go   # 18 runs

One container per card of CARDS, in parallel (the author, 17/11: compare total cost, not the price per hour).

One container: the corpus and the option-E file are loaded once, then M1, M2-nombre and M2-marques train for
BENCH_STEPS steps in float32 and in bf16 (float32 weights, bf16 autocast), same seed, one dev check at the end.
Returns seconds per step, peak GPU memory, final loss and the dev selection accuracy; the local entrypoint writes
them to results/jalon1/modal_bench/. Nothing is kept on Modal. After it: `modal app list` (nothing running).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = "/app"
GPU = "L4"  # default of the decorator; each card is chosen with with_options
CARDS = os.environ.get("CTE_GPUS", "L4,L40S,A100-40GB").split(",")
BENCH_STEPS = 100
# Modal prices of 17/11 ($/s): L4 0.000222, L40S 0.000542, A100-40GB 0.000583, plus 4 CPU cores 0.0000524.
# 10 min per card caps the worst case at about 0.9 $ for the three cards.
TIMEOUT_MIN = 10
ARMS = ("global", "m2_number", "m2_marks")
PRECISIONS = ("float32", "bf16")

app = modal.App("cte-jalon1")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("uv==0.11.7")
    .env({"UV_PYTHON_DOWNLOADS": "never", "UV_PROJECT_ENVIRONMENT": f"{APP}/.venv"})
    .add_local_file(ROOT / "pyproject.toml", f"{APP}/pyproject.toml", copy=True)
    .add_local_file(ROOT / "uv.lock", f"{APP}/uv.lock", copy=True)
    .run_commands(f"cd {APP} && uv sync --frozen --no-install-project --compile-bytecode")
    .env({"PATH": f"{APP}/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .add_local_dir(ROOT / "data" / "corpus_j1", f"{APP}/data/corpus_j1", copy=True)
    .add_local_dir(ROOT / "src", f"{APP}/src", copy=True, ignore=["**/__pycache__/**", "**/*.egg-info/**"])
    .run_commands(f"cd {APP} && uv pip install --no-deps -e .")
)


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, timeout=TIMEOUT_MIN * 60)
def bench(steps: int = BENCH_STEPS) -> dict:
    import time

    import torch

    from constrained_trace_ebm import config, jalon1, option_e, train
    from constrained_trace_ebm.dataset import DEV, FIT, load_corpus

    os.chdir(APP)
    started = time.time()
    corpus = load_corpus(Path("data/corpus_j1"))
    rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
    fit, dev = jalon1.examples(corpus, rows, FIT), jalon1.dev_slice(jalon1.examples(corpus, rows, DEV))
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "steps": steps,
           "prepare_seconds": round(time.time() - started, 1), "runs": []}
    for arm in ARMS:
        for precision in PRECISIONS:
            torch.cuda.reset_peak_memory_stats()
            result = train.train_one(
                corpus, arm=arm, grid_index=0, model_seed=0, checkpoint_dir=Path("/tmp/ckpt"), budget=steps,
                frozen=config.FrozenConfig(dev_eval_every_steps=steps), training_examples=fit, dev_examples=dev,
                cache=cache, declare_moment=False, precision=precision, device="cuda")
            out["runs"].append({
                "arm": arm, "precision": precision, "wall_seconds": round(result.wall_seconds, 1),
                "seconds_per_step": round(result.wall_seconds / steps, 4),
                "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "final_loss": result.final_loss, "dev_accuracy": result.best_dev_accuracy,
                "nonfinite_losses": result.nonfinite_losses})
            print(json.dumps(out["runs"][-1]), flush=True)
    out["total_seconds"] = round(time.time() - started, 1)
    return out


CURVE_STEPS, CURVE_EVERY = 17_000, 500  # 5 epochs of the 218 253 fit examples; dev selection every 500 steps
CURVE_ARMS = ("global", "m2_number")
CURVE_TIMEOUT_MIN = 90  # M2-nombre measured at 0.19 s/step on the L40S: about 55 min; caps it near 3.4 $


@app.function(image=image, gpu="L40S", cpu=4.0, memory=16384, timeout=CURVE_TIMEOUT_MIN * 60)
def curve(arm: str, steps: int = CURVE_STEPS, every: int = CURVE_EVERY) -> dict:
    """One long float32 run, seed 0, grid point 0: where does the dev selection accuracy stop rising?"""
    import time

    import torch

    from constrained_trace_ebm import config, jalon1, option_e, train
    from constrained_trace_ebm.dataset import DEV, FIT, load_corpus

    os.chdir(APP)
    started = time.time()
    corpus = load_corpus(Path("data/corpus_j1"))
    rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
    fit, dev = jalon1.examples(corpus, rows, FIT), jalon1.dev_slice(jalon1.examples(corpus, rows, DEV))
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    prepared = time.time() - started
    result = train.train_one(
        corpus, arm=arm, grid_index=0, model_seed=0, checkpoint_dir=Path("/tmp/ckpt"), budget=steps,
        frozen=config.FrozenConfig(dev_eval_every_steps=every), training_examples=fit, dev_examples=dev, cache=cache,
        declare_moment=False, precision="float32", device="cuda",
        log=lambda point: print(json.dumps({"arm": arm, **point}), flush=True))
    return {"arm": arm, "gpu": torch.cuda.get_device_name(0), "steps": steps, "every": every,
            "prepare_seconds": round(prepared, 1), "train_seconds": round(result.wall_seconds, 1),
            "best_step": result.best_step, "best_dev_accuracy": result.best_dev_accuracy,
            "final_loss": result.final_loss, "nonfinite_losses": result.nonfinite_losses}


LEVER_STEPS, LEVER_EVERY = 300, 100


@app.function(image=image, gpu="L40S", cpu=4.0, memory=16384, timeout=10 * 60)
def levers(arm: str = "m2_number", steps: int = LEVER_STEPS, which: str = "base,batch,pack,compile") -> dict:
    """Ways to fill the card (the author, 17/11): torch.compile, bigger batches, three runs side by side.
    Rate per interval of LEVER_EVERY steps, from the time of each dev check, so compilation shows apart."""
    import itertools
    import subprocess
    import time

    import torch

    from constrained_trace_ebm import config, jalon1, option_e, train
    from constrained_trace_ebm.dataset import DEV, FIT, load_corpus

    os.chdir(APP)
    started = time.time()
    corpus = load_corpus(Path("data/corpus_j1"))
    rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
    fit, dev = jalon1.examples(corpus, rows, FIT), jalon1.dev_slice(jalon1.examples(corpus, rows, DEV))
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    warmed = cache.warm(fit + dev)
    out = {"prepare_seconds": round(time.time() - started, 1), "warmed": warmed, "runs": []}

    def one(name, batch, compiled):
        marks = [time.time()]
        result = train.train_one(
            corpus, arm=arm, grid_index=0, model_seed=0, checkpoint_dir=Path("/tmp/ckpt"), budget=steps,
            frozen=config.FrozenConfig(dev_eval_every_steps=LEVER_EVERY, batch_size=batch), training_examples=fit,
            dev_examples=dev, cache=cache, declare_moment=False, precision="float32", device="cuda",
            compile_model=compiled, log=lambda point: marks.append(time.time()))
        intervals = [round((b - a) / LEVER_EVERY, 4) for a, b in itertools.pairwise(marks)]
        out["runs"].append({"name": name, "batch": batch, "seconds_per_step_by_interval": intervals,
                            "final_loss": result.final_loss, "dev_accuracy": result.best_dev_accuracy})
        print(json.dumps(out["runs"][-1]), flush=True)

    if "base" in which:
        one("base", 64, False)
    if "batch" in which:
        one("batch256", 256, False)
        one("batch512", 512, False)
    torch.cuda.empty_cache()  # 17/11: the cached batch-512 memory (44 GB) left nothing for the three runs below
    # three runs side by side on the one card, each its own process (seeds 0, 1, 2)
    t = time.time()
    procs = [] if "pack" not in which else [subprocess.Popen(["python", "-m", "constrained_trace_ebm.jalon1", "train", "data/corpus_j1",
                               "data/corpus_j1/option_e.json", arm, str(steps), f"/tmp/pack{i}", str(i), "float32",
                               "cuda"], stdout=subprocess.DEVNULL) for i in range(3)]
    for proc in procs:
        proc.wait()
    if procs:
        reports = [json.loads(Path(f"/tmp/pack{i}/{arm}_s{i}_{steps}.json").read_text()) for i in range(3)]
        out["pack3"] = {"wall_seconds": round(time.time() - t, 1),
                        "seconds_per_step_each": [r["seconds_per_step"] for r in reports],
                        "prepare_seconds_each": [r["prepare_seconds"] for r in reports]}
        print(json.dumps(out["pack3"]), flush=True)
    # last: compilation, one graph per batch length (dynamic shapes broke inductor on 17/11: CantSplit)
    import torch._dynamo

    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.recompile_limit = 64
    try:
        if "compile" in which:
            one("compile", 64, True)
    except Exception as error:  # noqa: BLE001 -- the other levers are already measured
        out["compile_error"] = repr(error)[:500]
    return out


# ---------------------------------------------------------------------------
# The full run: 3 seeds x 6 arms, float32 on L40S (one card type for the whole study), then the float64
# evaluation of each checkpoint on CPU containers. Checkpoints and evaluations live on the Volume until fetched:
#   ../least-action-wm/.venv/bin/modal volume get cte-train full results/jalon1/
# then deleted (`modal volume delete cte-train --yes`): Modal bills Volume storage.
# ---------------------------------------------------------------------------

VOL = "/vol"
volume = modal.Volume.from_name("cte-train", create_if_missing=True, version=2)
FULL_ARMS = ("global", "c0", "c1p", "c2", "m2_number", "m2_marks")
SEEDS = (0, 1, 2)
TRAIN_TIMEOUT_H = 3  # M2 at 17 000 steps: about 1 h measured on the L40S


@app.function(image=image, gpu="L40S", cpu=4.0, memory=16384, volumes={VOL: volume}, timeout=TRAIN_TIMEOUT_H * 3600)
def train_full(arm: str, seed: int, steps: int) -> str:
    from constrained_trace_ebm import jalon1

    os.chdir(APP)
    out = Path(VOL) / "full"
    if not (out / f"{arm}_g0_s{seed}.pt").exists():
        jalon1.run(Path("data/corpus_j1"), Path("data/corpus_j1/option_e.json"), arm, steps, out, seed,
                   precision="float32", device="cuda")
        volume.commit()
    evaluate_full.spawn(arm, seed)  # from here, on the CPU: the GPU is released, the local terminal not needed
    return f"{arm} s{seed}: trained, evaluation spawned"


@app.function(image=image, cpu=8.0, memory=16384, volumes={VOL: volume}, timeout=3 * 3600)
def evaluate_full(arm: str, seed: int) -> str:
    """float64 on the CPU, as on the Mac: the measurement contract (config.MODEL_DTYPE)."""
    from constrained_trace_ebm import jalon1

    os.chdir(APP)
    out = Path(VOL) / "full"
    volume.reload()
    if (out / f"eval_dev_{arm}_s{seed}.json").exists():
        return f"{arm} s{seed}: already evaluated"
    jalon1.evaluate(Path("data/corpus_j1"), Path("data/corpus_j1/option_e.json"), out / f"{arm}_g0_s{seed}.pt", out)
    volume.commit()
    return f"{arm} s{seed}: evaluated"


def _full(steps: int, go: bool) -> None:
    runs = [(arm, seed) for arm in FULL_ARMS for seed in SEEDS]
    print(f"full on L40S: {len(runs)} runs x {steps} steps (float32), then float64 evaluation on CPU")
    if not go:
        print("nothing launched (add --go, with the author's go-ahead)")
        return
    for run in runs:  # with --detach the runs go on without this terminal; a rerun skips what is done
        train_full.spawn(*run, steps)
    print("spawned; follow with `modal app logs cte-jalon1`, fetch with `modal volume get cte-train full ...`")


@app.local_entrypoint()
def main(go: bool = False, steps: int = BENCH_STEPS, mode: str = "bench", which: str = "base,batch,pack,compile") -> None:
    if mode == "levers":
        print("levers on L40S: M2-nombre, base / compile / batch 256 / batch 512, then 3 runs side by side")
        if not go:
            print("nothing launched (add --go, with the author's go-ahead)")
            return
        result = levers.remote(which=which)
        out = ROOT / "results" / "jalon1" / "modal_bench"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"levers_L40S_{which.replace(',', '_')}.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
        return
    if mode == "full":
        _full(steps, go)
        return
    if mode == "curve":
        print(f"curve on L40S: {CURVE_ARMS} x {CURVE_STEPS} steps, dev every {CURVE_EVERY}, timeout {CURVE_TIMEOUT_MIN} min")
        if not go:
            print("nothing launched (add --go, with the author's go-ahead)")
            return
        out = ROOT / "results" / "jalon1" / "modal_curve"
        out.mkdir(parents=True, exist_ok=True)
        calls = {arm: curve.spawn(arm) for arm in CURVE_ARMS}
        for arm, call in calls.items():
            try:
                result = call.get()
            except Exception as error:  # noqa: BLE001 -- the dev points already printed stay in the local log
                result = {"arm": arm, "error": repr(error)}
            (out / f"curve_{arm}.json").write_text(json.dumps(result, indent=1))
            print(json.dumps(result, indent=1))
        return
    plan = f"bench on {CARDS}: {len(ARMS)} models x {PRECISIONS} x {steps} steps, one container per card, timeout {TIMEOUT_MIN} min"
    print(plan)
    if not go:
        print("nothing launched (add --go, with the author's go-ahead)")
        return
    out = ROOT / "results" / "jalon1" / "modal_bench"
    out.mkdir(parents=True, exist_ok=True)
    calls = {card: bench.with_options(gpu=card).spawn(steps) for card in CARDS}
    for card, call in calls.items():
        try:
            result = call.get()
        except Exception as error:  # noqa: BLE001 -- a card that fails or times out does not lose the others
            result = {"error": repr(error)}
        (out / f"bench_{card}_{steps}.json").write_text(json.dumps(result, indent=1))
        print(card, json.dumps(result, indent=1))

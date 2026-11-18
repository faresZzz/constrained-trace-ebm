"""Jalon 1 on Modal: the GPU measurement first (protocol step 6, again on a GPU), no Volume.

    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py            # prints the plan, launches NOTHING
    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py --go       # paid GPU: only with the author's go-ahead
    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py --mode curve --go   # learning curve, 2 x L40S
    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py --mode full --steps 300 --arms global,m2_number --seeds 0,1 --sub smoke --rung-every 250 --go
    ../least-action-wm/.venv/bin/modal run --detach scripts/modal_jalon1.py --mode full --steps 12000 --go   # 18 runs
    ../least-action-wm/.venv/bin/modal run --detach scripts/modal_jalon1.py --mode full --steps 12000 --eval-arms global,c0,c1p,c2 --go
    ../least-action-wm/.venv/bin/modal run --detach scripts/modal_jalon1.py --mode evaluate --arms m2_number,m2_marks --go   # later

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

def _git(*args: str) -> str | None:
    """None inside the container (no git there): this module is imported on both sides."""
    import subprocess

    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    except FileNotFoundError:
        return None


# the image carries the commit it was built from; in the container these read back the image's values
GIT_COMMIT = _git("rev-parse", "HEAD") or os.environ.get("CTE_GIT_COMMIT", "")
_status = _git("status", "--porcelain", "--untracked-files=no", "src", "scripts")
GIT_DIRTY = bool(_status) if _status is not None else os.environ.get("CTE_GIT_DIRTY") == "True"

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
    .env({"CTE_GIT_COMMIT": GIT_COMMIT, "CTE_GIT_DIRTY": str(GIT_DIRTY)})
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
TRAIN_TIMEOUT_H = 3  # M2: 12 000 steps x 0.32 s/step with three side by side (17/11) = 64 min


@app.function(image=image, gpu="L40S", cpu=4.0, memory=16384, volumes={VOL: volume}, timeout=TRAIN_TIMEOUT_H * 3600)
def train_arm(arm: str, steps: int, seeds: list[int], sub: str, rung_every: int = 3000, evaluate: bool = True) -> str:
    """The seeds of one arm side by side on one card (x1.9 throughput, 17/11), each its own process: every run
    is exactly the run it would be alone. Seeds already trained are skipped; each evaluation is then spawned, unless
    `evaluate` is off (budget, 17/11): `--mode evaluate` runs it later from the checkpoint on the Volume."""
    import subprocess
    import time

    os.chdir(APP)
    out = Path(VOL) / sub
    out.mkdir(parents=True, exist_ok=True)
    todo = [seed for seed in seeds if not (out / f"{arm}_g0_s{seed}.pt").exists()]
    manifest = {"arm": arm, "steps": steps, "seeds": todo, "git_commit": os.environ.get("CTE_GIT_COMMIT"),
                "git_dirty": os.environ.get("CTE_GIT_DIRTY"), "started": time.time(), "precision": "float32",
                "nvidia_smi": subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False).stdout,
                "pip_freeze": subprocess.run(["uv", "pip", "freeze"], capture_output=True, text=True, check=False).stdout}
    env = {**os.environ, "CTE_RUNG_EVERY": str(rung_every)}
    procs = {seed: subprocess.Popen(
        ["python", "-m", "constrained_trace_ebm.jalon1", "train", "data/corpus_j1", "data/corpus_j1/option_e.json",
         arm, str(steps), str(out), str(seed), "float32", "cuda"], env=env,
        stdout=open(out / f"train_{arm}_s{seed}.log", "w"),  # noqa: SIM115 -- open for the process lifetime
        stderr=subprocess.STDOUT) for seed in todo}
    while any(proc.poll() is None for proc in procs.values()):
        time.sleep(60)
        volume.commit()  # progress lines and rungs reach the Volume as they come, not only at the end
    failed = [seed for seed, proc in procs.items() if proc.returncode != 0]
    manifest.update({"ended": time.time(), "failed": failed})
    (out / f"manifest_{arm}.json").write_text(json.dumps(manifest, indent=1))
    volume.commit()
    if not evaluate:
        return f"{arm}: trained {todo}, failed {failed}, evaluation left for later"
    for seed in seeds:
        if seed not in failed:
            evaluate_full.spawn(arm, seed, sub)  # on the CPU from here: the GPU is released
    return f"{arm}: trained {todo}, failed {failed}, evaluations spawned"


@app.function(image=image, cpu=8.0, memory=16384, volumes={VOL: volume}, timeout=5 * 3600)
def evaluate_full(arm: str, seed: int, sub: str) -> str:
    """float64 on the CPU, as on the Mac: the measurement contract (config.MODEL_DTYPE)."""
    from constrained_trace_ebm import jalon1

    os.chdir(APP)
    out = Path(VOL) / sub
    volume.reload()
    if (out / f"eval_dev_{arm}_s{seed}.json").exists():
        return f"{arm} s{seed}: already evaluated"
    try:
        jalon1.evaluate(Path("data/corpus_j1"), Path("data/corpus_j1/option_e.json"), out / f"{arm}_g0_s{seed}.pt", out)
    except Exception as error:  # noqa: BLE001 -- the error itself is kept with the results
        import traceback

        (out / f"eval_error_{arm}_s{seed}.txt").write_text(traceback.format_exc())
        volume.commit()
        return f"{arm} s{seed}: evaluation failed: {error!r}"
    volume.commit()
    return f"{arm} s{seed}: evaluated"


def _full(steps: int, go: bool, arms: str, seeds: str, sub: str, rung_every: int, eval_arms: str) -> None:
    arm_list, seed_list = arms.split(","), [int(x) for x in seeds.split(",")]
    evaluated = set(arm_list) if eval_arms == "all" else set(eval_arms.split(",")) - {""}
    print(f"{sub} on L40S: {arm_list} x seeds {seed_list} x {steps} steps (float32, one card per arm), "
          f"then float64 evaluation on CPU of {sorted(evaluated) or 'none'} (the others: --mode evaluate, later)")
    print(f"code: commit {GIT_COMMIT[:7]}, src/scripts {'DIRTY' if GIT_DIRTY else 'clean'}")
    if not go:
        print("nothing launched (add --go, with the author's go-ahead)")
        return
    if GIT_DIRTY:
        raise SystemExit("commit src/ and scripts/ first: the results must name the code that made them")
    calls = [train_arm.spawn(arm, steps, seed_list, sub, rung_every, arm in evaluated) for arm in arm_list]
    for call in calls:  # run with --detach: the evaluations spawned inside go on without this terminal
        try:
            print(call.get(), flush=True)
        except Exception as error:  # noqa: BLE001 -- the other arms go on; a rerun skips what is done
            print(repr(error), flush=True)
    print(f"fetch: modal volume get cte-train {sub} results/jalon1/ ; then modal volume delete cte-train --yes")


def _evaluate_later(go: bool, arms: str, seeds: str, sub: str) -> None:
    """The evaluations left out of a full run, from the checkpoints on the Volume (one CPU container each)."""
    pairs = [(arm, int(seed)) for arm in arms.split(",") for seed in seeds.split(",")]
    print(f"{sub}: float64 evaluation on CPU of {pairs}")
    if not go:
        print("nothing launched (add --go, with the author's go-ahead)")
        return
    calls = [evaluate_full.spawn(arm, seed, sub) for arm, seed in pairs]
    for call in calls:
        try:
            print(call.get(), flush=True)
        except Exception as error:  # noqa: BLE001 -- a rerun skips what is already evaluated
            print(repr(error), flush=True)


@app.local_entrypoint()
def main(go: bool = False, steps: int = BENCH_STEPS, mode: str = "bench", which: str = "base,batch,pack,compile",
         arms: str = ",".join(FULL_ARMS), seeds: str = "0,1,2", sub: str = "full", rung_every: int = 3000,
         eval_arms: str = "all") -> None:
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
        _full(steps, go, arms, seeds, sub, rung_every, eval_arms)
        return
    if mode == "evaluate":
        _evaluate_later(go, arms, seeds, sub)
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

"""Jalon 1 on Modal: the GPU measurement first (protocol step 6, again on a GPU), no Volume.

    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py            # prints the plan, launches NOTHING
    ../least-action-wm/.venv/bin/modal run scripts/modal_jalon1.py --go       # paid GPU: only with the author's go-ahead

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


@app.local_entrypoint()
def main(go: bool = False, steps: int = BENCH_STEPS) -> None:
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
        except Exception as error:  # a card that fails or times out does not lose the others
            result = {"error": repr(error)}
        (out / f"bench_{card}_{steps}.json").write_text(json.dumps(result, indent=1))
        print(card, json.dumps(result, indent=1))

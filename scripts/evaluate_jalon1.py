"""Jalon 1: the float64 evaluation of trained checkpoints, here or on any server (Mac, RunPod, ...).

    python scripts/evaluate_jalon1.py results/jalon1/full                       # print the plan, run nothing
    python scripts/evaluate_jalon1.py results/jalon1/full --go --jobs 2 --threads 4
    python scripts/evaluate_jalon1.py results/jalon1/full --go --arms m2_number,m2_marks --jobs 6 --threads 4
    python scripts/evaluate_jalon1.py results/jalon1/full --go --arms m2_number,m2_marks --parts auto   # a big server

`--parts auto` cuts every evaluation into parts (`jalon1 evaluate-part`, one thread each) so that every core the
machine gives this process works until the end, then merges each evaluation (`jalon1 merge`) into the same files
as in one piece. Cores and memory are read from the container limits (cgroup, CPU affinity), not from the host.

Each checkpoint `<arm>_g0_s<seed>.pt` (the best one; the rungs are left alone) is evaluated by its own process,
`python -m constrained_trace_ebm.jalon1 evaluate`, on the CPU in float64, as on Modal. Checkpoints already
evaluated (an `eval_dev_<arm>_s<seed>.json` next to them) are skipped, so a stopped run is resumed by rerunning
it. One M2 evaluation took 1 h 40 to 2 h on 8 Modal cores (17/11); its recurrent steps use few threads well, so
several evaluations side by side with few threads each beat one with many.

Everything the analysis needs is written next to the checkpoints: `eval_dev_*.json/.npz`, one log per evaluation,
and `eval_manifest_<host>_<time>.json` (machine, threads, code, durations, return codes).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = re.compile(r"^(?P<arm>.+)_g0_s(?P<seed>\d+)\.pt$")  # the rungs (`..._rung3000.pt`) do not match


def todo(folder: Path, arms: set[str] | None = None, split: str = "dev") -> list[tuple[str, int, Path]]:
    """(arm, seed, checkpoint) still to evaluate, in a stable order."""
    out = []
    for path in sorted(folder.glob("*_g0_s*.pt")):
        match = CHECKPOINT.match(path.name)
        if not match or (arms and match["arm"] not in arms):
            continue
        arm, seed = match["arm"], int(match["seed"])
        if not (folder / f"eval_{split}_{arm}_s{seed}.json").exists():
            out.append((arm, seed, path))
    return out


def _code() -> dict:
    """The commit the code came from: git when there is one, else the file the bundle carries."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        stamp = ROOT / "BUNDLE_COMMIT"
        commit = stamp.read_text().strip() if stamp.exists() else ""
    import torch

    return {"git_commit": commit, "torch": torch.__version__, "python": sys.version.split()[0]}


GB_PER_PROCESS = 1.5  # one M2 evaluation process: 0.6 GB measured on the Mac (18/11), margin for the peaks
UNITS_PER_WORKER = 3  # parts per worker: the slower evaluations (M2-marques) do not leave cores idle at the end


def usable_cores() -> int:
    """Cores this process may use: CPU affinity, then the cgroup quota (a container sees the host's cores)."""
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cores = min(cores, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return cores


def usable_memory_gb() -> float:
    """Memory this process may use: physical memory, then the cgroup limit."""
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit != "max":
            total = min(total, int(limit))
    except (OSError, ValueError):
        pass
    return total / 2**30


def plan_parts(n_evals: int, cores: int, memory_gb: float) -> tuple[int, int]:
    """(processes side by side, parts per evaluation): one thread per process, as many processes as cores
    and memory allow, and enough parts that every process has work until the end."""
    jobs = max(1, min(cores, int(memory_gb // GB_PER_PROCESS)))
    parts = max(1, -(-UNITS_PER_WORKER * jobs // max(1, n_evals)))
    return jobs, parts


def _part(arm: str, seed: int, path: Path, index: int, count: int, folder: Path, split: str) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    started = time.time()
    logs = folder / "part_logs"
    logs.mkdir(exist_ok=True)
    with open(logs / f"{split}_{arm}_s{seed}_{index}of{count}.log", "w") as log:
        code = subprocess.run(
            [sys.executable, "-m", "constrained_trace_ebm.jalon1", "evaluate-part", str(ROOT / "data/corpus_j1"),
             str(ROOT / "data/corpus_j1/option_e.json"), str(path), str(folder), split, str(index), str(count)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    result = {"arm": arm, "seed": seed, "part": index, "returncode": code, "seconds": round(time.time() - started, 1)}
    print(json.dumps(result), flush=True)
    return result


def _merge(arm: str, seed: int, path: Path, count: int, folder: Path, split: str) -> dict:
    with open(folder / f"eval_{split}_{arm}_s{seed}.log", "w") as log:
        code = subprocess.run(
            [sys.executable, "-m", "constrained_trace_ebm.jalon1", "merge", str(ROOT / "data/corpus_j1/option_e.json"),
             str(path), str(folder), split, str(count)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    result = {"arm": arm, "seed": seed, "merged": count, "returncode": code}
    print(json.dumps(result), flush=True)
    return result


def run_parts(work: list, folder: Path, split: str, jobs: int, count: int) -> list[dict]:
    """Every missing part of every evaluation (part 0 of all, then part 1, ...), then one merge per evaluation."""
    units = [(arm, seed, path, i) for i in range(count) for arm, seed, path in work
             if not (folder / f"part_{split}_{arm}_s{seed}_{i}of{count}.npz").exists()]  # a rerun resumes
    with ThreadPoolExecutor(jobs) as pool:
        done = list(pool.map(lambda u: _part(*u, count, folder, split), units))
    failed = {(r["arm"], r["seed"]) for r in done if r["returncode"]}
    merged = [_merge(arm, seed, path, count, folder, split) for arm, seed, path in work if (arm, seed) not in failed]
    return done + merged


def _one(arm: str, seed: int, path: Path, folder: Path, split: str, threads: int) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    started = time.time()
    with open(folder / f"eval_{split}_{arm}_s{seed}.log", "w") as log:
        code = subprocess.run(
            [sys.executable, "-m", "constrained_trace_ebm.jalon1", "evaluate", str(ROOT / "data/corpus_j1"),
             str(ROOT / "data/corpus_j1/option_e.json"), str(path), str(folder), split],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    result = {"arm": arm, "seed": seed, "returncode": code, "seconds": round(time.time() - started, 1)}
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--arms", default="", help="comma list; all arms when empty")
    parser.add_argument("--jobs", type=int, default=1, help="evaluations side by side")
    parser.add_argument("--threads", type=int, default=8, help="torch threads per evaluation")
    parser.add_argument("--split", default="dev", help="dev; test_structural is read once (jalon1.read_once)")
    parser.add_argument("--parts", default="", help="'auto', or a number of parts per evaluation (dev only)")
    parser.add_argument("--go", action="store_true")
    args = parser.parse_args()

    folder = args.folder.resolve()
    work = todo(folder, set(args.arms.split(",")) - {""} or None, args.split)
    if args.parts:
        if args.split != "dev":
            raise SystemExit("--parts: dev only (test_structural is read in one piece)")
        cores, memory = usable_cores(), usable_memory_gb()
        jobs, count = plan_parts(len(work), cores, memory)
        if args.parts != "auto":
            count = int(args.parts)
        print(f"{len(work)} evaluations on {platform.node()} ({cores} usable cores, {memory:.0f} GB): "
              f"{[(a, s) for a, s, _ in work]}, {count} parts each, {jobs} processes x 1 thread")
        if not args.go or not work:
            print("nothing run (add --go)" if work else "nothing to evaluate")
            return
        manifest = {"host": platform.node(), "machine": platform.platform(), "cores": cores, "memory_gb": round(memory, 1),
                    "jobs": jobs, "threads": 1, "parts": count, "split": args.split, "started": time.time(), **_code()}
        manifest["runs"] = run_parts(work, folder, args.split, jobs, count)
        manifest["ended"] = time.time()
        stamp = time.strftime("%Y%m%dT%H%M%S")
        (folder / f"eval_manifest_{platform.node()}_{stamp}.json").write_text(json.dumps(manifest, indent=1))
        failed = sorted({(r["arm"], r["seed"]) for r in manifest["runs"] if r["returncode"]})
        print(f"done; failed: {failed or 'none'}")
        sys.exit(1 if failed else 0)
    cores = os.cpu_count()
    print(f"{len(work)} evaluations on {platform.node()} ({cores} cores): {[(a, s) for a, s, _ in work]}, "
          f"{args.jobs} side by side x {args.threads} threads")
    if args.jobs * args.threads > (cores or 1):
        print(f"warning: {args.jobs} x {args.threads} threads > {cores} cores, the evaluations will share them")
    if not args.go or not work:
        print("nothing run (add --go)" if work else "nothing to evaluate")
        return
    manifest = {"host": platform.node(), "machine": platform.platform(), "cores": cores, "jobs": args.jobs,
                "threads": args.threads, "split": args.split, "started": time.time(), **_code()}
    with ThreadPoolExecutor(args.jobs) as pool:
        manifest["runs"] = list(pool.map(lambda w: _one(*w, folder, args.split, args.threads), work))
    manifest["ended"] = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (folder / f"eval_manifest_{platform.node()}_{stamp}.json").write_text(json.dumps(manifest, indent=1))
    failed = [(r["arm"], r["seed"]) for r in manifest["runs"] if r["returncode"]]
    print(f"done; failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

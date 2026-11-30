"""Milestone 2, step 6: the sealed set, read once (protocol B, "La porte"; D13; journal 27/11; the author's go 26/11).

    .venv/bin/python scripts/jalon2_step6.py run [--workers 8]          # the sealed read, once
    .venv/bin/python scripts/jalon2_step6.py run --smoke-fit 3 --out D  # the same chain on 3 FIT machines, no lock

The arm retained on dev (A0) is declared in the lock first; then each (arm, seed) is served once by
`sealed.load_sealed`, which checks both frozen files' sha256 before recording the read: A0 seeds first, then A1,
A2, A2-ladder, A3, the rule-blind control, and the model-free controls last. Each served read is cut into
`workers` shards run side by side (spawned processes) and written as part files, then `jalon2_read.analyse` runs on them as on
dev. The sealed rules are rebuilt by step 2's own path (held-out roots of the draw, D18 filter, option E, k*).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import time

from constrained_trace_ebm import jalon2_read
from constrained_trace_ebm.exact import sealed

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEP2, STEP5 = _script("jalon2_step2"), _script("jalon2_step5")
OUT = ROOT / "results/jalon2/step6/sealed"
LOCK = ROOT / "results/jalon2/step6/sealed_lock.json"
RETAINED = "a0"  # dev, step 5 (journal 26/11)
ORDER = [("a0", s) for s in (0, 1, 2)] + [(a, s) for a in ("a1", "a2", "a2l", "a3") for s in (0, 1, 2)] \
    + [("blind", s) for s in (0, 1, 2)] + [("controls", 0)]


def checkpoint(arm, seed):
    return ROOT / {"a0": f"results/jalon1/r1_train/m3s_s{seed}.pt", "a1": f"results/jalon2/step4/full/a1_s{seed}.pt",
                   "blind": f"results/jalon1/r1_train/m3s_blind_s{seed}.pt"}.get(
        arm, f"results/jalon2/step4/full6k/{arm}_s{seed}.pt")


def sealed_rules():
    """Step 2's path (`jalon2_step2.seal`), without drawing the repair pool again."""
    import os
    cwd = os.getcwd()
    os.chdir(ROOT)  # step 2 names its folders relative to the repository
    try:
        corpus = STEP2.heldout_corpus(STEP2.DRAW_DIR)
        kept, _ = STEP2.filter_against_j1(corpus.roots)
        rows = STEP2.option_rows(corpus, {r.fsm_hash for r in kept})
        sources, rules, _ = STEP2.STEP.kept_sources(corpus.specs, rows, "sealed")
        # before any lock entry: the same path must give back the frozen registry (its fingerprint), so every
        # sealed rule is rebuilt here without opening the sealed files
        pool, _ = STEP2.repair_pool([r.fsm_hash for r in kept], sources, rules)
        again = STEP2.STEP.freeze(pool, c=20)
        frozen = json.loads((ROOT / "results/jalon2/step2/freeze.json").read_text())["fingerprint"]
        if STEP2.STEP.fingerprint(again) != frozen or {r["rule_id"] for r in again} - set(rules):
            raise ValueError("the rebuilt sealed registry differs from the freeze: nothing read")
    finally:
        os.chdir(cwd)
    return rules


_SHARED = {}


def _init(registry, pairs, rules):
    _SHARED.update(registry=registry, pairs=pairs, rules=rules)


def _work(job):
    arm, seed, part, parts, out = job
    registry, pairs, rules = _SHARED["registry"], _SHARED["pairs"], _SHARED["rules"]
    if arm == "controls":
        result, name = STEP5.read_controls(registry, pairs, rules, part, parts), "controls"
    else:
        name = f"{arm}_s{seed}"
        result = STEP5.read_checkpoint(checkpoint(arm, seed), name, registry, pairs, rules, part, parts)
    STEP5._write(Path(out) / f"{name}_p{part}.json", result)
    return name, part


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke_fit:
        registry, pairs, rules = STEP5.load_fit(args.smoke_fit)
        serve = lambda arm, seed: (registry, pairs)
    else:
        rules = sealed_rules()
        sealed.declare(LOCK, RETAINED)

        def serve(arm, seed):
            files = sealed.load_sealed(ROOT / STEP2.SEALED_DIR, LOCK, arm, seed)
            return files[sealed.REGISTRY_FILE], files[sealed.PAIRS_FILE]
    ctx = mp.get_context("spawn")  # fork crashes on macOS (objc / MPS initialisation in the parent)
    log = out / "progress.jsonl"
    for arm, seed in ORDER:
        t0 = time.time()
        registry, pairs = serve(arm, seed)
        lost = {r["rule_id"] for r in registry} - set(rules)
        if lost:
            raise ValueError(f"{len(lost)} sealed rules not rebuilt")
        with ctx.Pool(args.workers, initializer=_init, initargs=(registry, pairs, rules)) as pool:
            done = pool.map(_work, [(arm, seed, p, args.workers, str(out)) for p in range(args.workers)])
        with log.open("a") as f:
            f.write(json.dumps(dict(arm=arm, seed=seed, parts=len(done), seconds=time.time() - t0,
                                    utc=time.strftime("%H:%M:%S", time.gmtime()))) + "\n")
        print(f"{arm} s{seed} done in {time.time() - t0:.0f} s", flush=True)
    required = ({"trigger": True, "response": True} if args.smoke_fit else
                {f: v["machines_covered"] >= 30 for f, v in
                 json.loads((ROOT / "results/jalon2/step2/freeze.json").read_text())["pairs"].items()})
    STEP5._write(out / "analysis.json", jalon2_read.analyse(out, required, retained=None if args.smoke_fit else RETAINED))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--smoke-fit", type=int, default=0)
    p.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    if args.smoke_fit and Path(args.out).resolve() == OUT.resolve():
        raise SystemExit("a smoke run writes elsewhere than the sealed folder")
    run(args)


if __name__ == "__main__":
    main()

"""One pass arms x traces (protocol task 7; tests T13, T14).

    MASTER_SEED, ARMS (21), DETERMINISTIC_ARMS (8)
    derive_seed(arm, instance_id, rep)   SHA-256 of (MASTER_SEED, arm, instance_id, rep)
    run_arm(arm, spec, inst, rep=0, rng=None)
                                         one arm on one instance; every output is
                                         judged by `oracle.check` (P5)
    fil_b_order(instances)               the 90 exploration instances in fil B's
                                         order, for the pilot's G0 seeds (random.Random(k))
    run_pass(name, jobs, out_dir)        one shard per instance (resumable),
                                         then one CSV per arm

    python -m constrained_trace_ebm.exact.run pilot|confirmation
"""

import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from constrained_trace_ebm import oracle
from constrained_trace_ebm.fsm import EVENTS, Trace
from constrained_trace_ebm.exact import dp, registry, rock5_variants, rounding, samplers, simultaneous

MASTER_SEED = 20261115
ARMS = (
    ["R1", "R1*", "R2", "R3", "R4"]
    + [f"G{k}" for k in range(7)]
    + ["U0", "U1", "U2"]
    + [f"S{s}_m{m}" for s in (1, 2) for m in (1, 4, 16)]
)
DETERMINISTIC_ARMS = frozenset({"R1", "R1*", "R2", "R3", "R4", "G1", "G6", "U0"})
REPEATS = 3  # random arms; deterministic arms run once
U_NOISE = {"U0": 0.0, "U1": 0.1, "U2": 1.0}
RESULTS = Path(__file__).resolve().parents[3] / "results" / "jalon0"


def derive_seed(arm, instance_id, rep):
    h = hashlib.sha256(f"{MASTER_SEED}|{arm}|{instance_id}|{rep}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def _search(arm, spec, a0, rng, seed):
    """(events, feu, extra) of one arm, before judging."""
    T = len(a0)
    if arm[0] in "RU":
        A = dp.from_spec(spec, T)
    if arm in ("R1", "R1*", "R2", "R3", "R4"):
        if arm == "R1":
            out = rounding.round_mu(A, a0)
        elif arm == "R1*":
            out = rounding.round_mu(A, a0, beta=rounding.beta_star(A))
        elif arm == "R2":
            out = rounding.round_p(A, a0)
        else:
            out = rounding.round_counter(A, a0, dp.dopt(A, a0)[0] if arm == "R3" else 3)
        return out.events, out.feu, {"first_dead_end": out.first_dead_end}
    if arm[0] == "G":
        out = rock5_variants.repair(spec, a0, rng, **rock5_variants.ARMS[arm])
        return out.events, out.feu_spent, {}
    if arm[0] == "U":
        z0 = simultaneous.start(a0, EVENTS, noise=U_NOISE[arm], rng=np.random.default_rng(seed))
        out = simultaneous.descend(A, z0)
        return out.events, out.feu, {"u_outcome": out.outcome, "p_final": out.p_final}
    sampler = samplers.random_sampler if arm.startswith("S1") else samplers.cem_sampler
    out = sampler(spec, a0, rng, int(arm.split("_m")[1]) * 3 * T)
    return out.events, out.feu_spent, {}


def run_arm(arm, spec, inst, rep=0, rng=None):
    """`rng` overrides the derived seed (the pilot's G0 replays fil B's random.Random(k))."""
    seed = derive_seed(arm, inst.instance_id, rep)
    a0 = tuple(inst.start_events)
    t0 = time.perf_counter()
    events, feu, extra = _search(arm, spec, a0, rng or random.Random(seed), seed)
    seconds = time.perf_counter() - t0
    events = tuple(events)
    valid = oracle.check(spec, Trace(events=events)).valid
    return {"arm": arm, "instance_id": inst.instance_id, "rep": rep, "d_opt": inst.d_opt,
            "horizon": len(a0), "events": events, "valid": valid, "feu": feu, "seconds": seconds,
            "hamming": sum(x != y for x, y in zip(a0, events)), **extra}


def fil_b_order(instances):
    """fil B's draw (fil_b/essai_solveurs.py): random.Random(MASTER_SEED).sample, 30 per d_opt."""
    rng = random.Random(MASTER_SEED)
    return [i for d in (1, 2, 3) for i in rng.sample([x for x in instances if x.d_opt == d], 30)]


def run_pass(name, jobs, out_dir=RESULTS):
    """`jobs`: [(spec, inst, {arm: rng or None})]; a finished instance's shard is skipped."""
    shards = out_dir / "shards" / name
    shards.mkdir(parents=True, exist_ok=True)
    for n, (spec, inst, arms) in enumerate(jobs, start=1):
        path = shards / f"{inst.instance_id.replace(':', '_')}.json"
        if path.exists():
            continue
        rows = []
        for arm, rng in arms.items():
            for rep in range(1 if arm in DETERMINISTIC_ARMS or rng else REPEATS):
                rows.append(run_arm(arm, spec, inst, rep, rng))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(path)  # atomic: a killed run never leaves a half shard
        print(f"{name} {n}/{len(jobs)} {inst.instance_id}", flush=True)
    _write_csvs(name, shards, out_dir / name)


def _write_csvs(name, shards, out):
    by_arm = {}
    for path in sorted(shards.glob("*.json")):
        for row in json.loads(path.read_text()):
            by_arm.setdefault(row["arm"], []).append(row)
    out.mkdir(parents=True, exist_ok=True)
    for arm, rows in by_arm.items():
        fields = sorted({k for r in rows for k in r})
        with open(out / f"{arm.replace('*', 'star')}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows({**r, "events": " ".join(r["events"])} for r in rows)


def main(which):
    from constrained_trace_ebm.dataset import DEV, load_corpus

    corpus = load_corpus()
    instances = registry.dev_registry(corpus)
    specs = {p.spec_id: p.spec for p in registry.guarded(corpus).pairs_for_tuning_split(DEV)}
    exploration, confirmation = registry.split(instances, registry.exploration_ids())
    if which == "pilot":
        ordered = fil_b_order(instances)
        assert {i.instance_id for i in ordered} == registry.exploration_ids(), "fil B order lost"
        jobs = [(specs[i.spec_id], i, {a: (random.Random(k) if a == "G0" else None) for a in ARMS})
                for k, i in enumerate(ordered)]
    else:
        jobs = [(specs[i.spec_id], i, dict.fromkeys(ARMS)) for i in confirmation]
    run_pass(which, jobs)


if __name__ == "__main__":
    main(sys.argv[1])

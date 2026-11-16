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
    instance_facts(spec, inst)           machine, cell, d_opt, N_opt, log|Sat| of one
                                         instance (the analysis needs no corpus)
    energy_rows(spec, inst)              A3: greedy descent from a0 on each of the
                                         seven energies of ENERGIES, judged by the oracle

    u_causes(spec, inst)                 protocol, "Issue de la descente simultanee": for a
                                         U0 trace that is not a success, U0 again with a
                                         longer clock (time too short?) and the start's
                                         tie count (symmetric start?)

    python -m constrained_trace_ebm.exact.run pilot|confirmation|energies|u_causes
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
from constrained_trace_ebm.exact import dp, energies, registry, rock5_variants, rounding, samplers, simultaneous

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
ENERGIES = ("E_conf", "d_opt", "E_b0.5", "E_b1", "E_b2", "E_b6", "E_bstar")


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


def instance_facts(spec, inst):
    A = dp.from_spec(spec, inst.horizon)
    d, n_opt = dp.dopt(A, tuple(inst.start_events))
    assert d == inst.d_opt, (inst.instance_id, d, inst.d_opt)
    return {"instance_id": inst.instance_id, "spec_id": inst.spec_id, "fsm_hash": inst.fsm_hash,
            "tier": inst.tier, "horizon": inst.horizon, "d_opt": d, "n_opt": n_opt,
            "log_sat": dp.log_sat_size(A)}


def energy_rows(spec, inst):
    """A3 and the d_opt part of gate A0 (theorem 5.3): one greedy descent per energy."""
    a0 = tuple(inst.start_events)
    A = dp.from_spec(spec, len(a0))
    stepper = energies.spec_stepper(spec)
    tables = {"E_conf": lambda a: energies.e_conf_table(stepper, a, A.alphabet),
              "d_opt": lambda a: dp.dopt_table(A, a)}
    for name, beta in (("E_b0.5", 0.5), ("E_b1", 1.0), ("E_b2", 2.0), ("E_b6", 6.0),
                       ("E_bstar", rounding.beta_star(A))):
        tables[name] = lambda a, b=beta: dp.e_beta_table(A, a, b)
    rows = []
    for name in ENERGIES:
        t0 = time.perf_counter()
        desc = energies.greedy_descent(tables[name], a0, A.alphabet, A.accepts)
        end = desc.path[-1]
        rows.append({"energy": name, "instance_id": inst.instance_id, "d_opt": inst.d_opt,
                     "outcome": desc.outcome, "steps": len(desc.path) - 1,
                     "hamming": sum(x != y for x, y in zip(a0, end)),
                     "valid": oracle.check(spec, Trace(events=end)).valid,
                     "seconds": time.perf_counter() - t0})
    return rows


def run_energies(name, jobs, out_dir=RESULTS):
    """Deterministic and cheap (minutes): no shards; one CSV of facts, one of descents."""
    facts, rows = [], []
    for n, (spec, inst) in enumerate(jobs, start=1):
        facts.append(instance_facts(spec, inst))
        rows += energy_rows(spec, inst)
        print(f"energies {name} {n}/{len(jobs)}", flush=True)
    out = out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    for fname, table in (("instances.csv", facts), ("energies.csv", rows)):
        with open(out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)


U_CLOCKS = (1000,)


def u_causes(spec, inst):
    a0 = tuple(inst.start_events)
    A = dp.from_spec(spec, len(a0))
    z0 = simultaneous.start(a0, A.alphabet)
    row = {"instance_id": inst.instance_id, "d_opt": inst.d_opt}
    for clock in U_CLOCKS:
        out = simultaneous.descend(A, z0, max_iter=clock)
        row[f"outcome_{clock}"], row[f"p_{clock}"], row[f"iter_{clock}"] = out.outcome, out.p_final, out.iterations
    # symmetric start: at the first U step, positions where two events tie for the top of mu_t
    q1 = np.sort(dp.posterior(A, z0), axis=1)
    row["tied_positions_step1"] = int(np.sum(np.isclose(q1[:, -1], q1[:, -2], rtol=0, atol=1e-12)))
    return row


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
    if which == "u_causes":
        import csv as _csv
        u0 = {r["instance_id"]: r for r in _csv.DictReader(open(RESULTS / "confirmation" / "U0.csv"))}
        todo = [i for i in confirmation if u0[i.instance_id]["u_outcome"] != "success"]
        rows = []
        for n, i in enumerate(todo, start=1):
            rows.append(u_causes(specs[i.spec_id], i))
            print(f"u_causes {n}/{len(todo)}", flush=True)
        with open(RESULTS / "confirmation" / "u_causes.csv", "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return
    if which == "energies":
        for name, part in (("pilot", exploration), ("confirmation", confirmation)):
            run_energies(name, [(specs[i.spec_id], i) for i in part])
        return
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

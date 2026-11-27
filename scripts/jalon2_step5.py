"""Milestone 2, step 5: read of dev (protocol B, "La porte", "H4 et H5", "Les mesures"; journal 26/11).

    .venv/bin/python scripts/jalon2_step5.py read --checkpoint P --name a1_s0 --out DIR [--part i --parts n]
    .venv/bin/python scripts/jalon2_step5.py controls --out DIR [--part i --parts n]
    .venv/bin/python scripts/jalon2_step5.py analyse --dir DIR --out FILE
    .venv/bin/python scripts/jalon2_step5.py time-fit --checkpoint P --rows 12 --out FILE   (timing on FIT rows, no dev)

`read` runs one checkpoint on the frozen dev registries of step 1 (fingerprint checked first): solver D on every
repair row (G1, H4, measures 2-5), the exact path rates and two energies on half X (H5), solver B at the arm's
beta(s) (H4 flou), and solver D under the swapped rule on every frozen pair (G2). `controls` runs the model-free
rivals on the same rows: exact d_S (D), judge E* (D), random (statement 3), E_beta beta = 6 (D), E_conf (D),
-log P at beta_S and at 6 (B), and the exact energy under S' on the pairs (J_rep = 1). The analysis is
`src/constrained_trace_ebm/jalon2_read.py`. No sealed or test_structural file is named here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from constrained_trace_ebm import dataset, jalon2_arms as J, oracle
from constrained_trace_ebm.exact import descend as D, dp, energies
from constrained_trace_ebm.fsm import EVENTS, Trace
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.properties import Never, RespondWithin

ROOT = Path(__file__).resolve().parents[1]
STEP1 = ROOT / "results/jalon2/step1"
_spec1 = importlib.util.spec_from_file_location("jalon2_step1", Path(__file__).with_name("jalon2_step1.py"))
STEP = importlib.util.module_from_spec(_spec1)
_spec1.loader.exec_module(STEP)

# Solver B betas, fixed on fit at step 4 (journal 25/11): 6 for every arm (protocol), plus the fit choice when it
# differs (A1: 4). A3 is read at 6 only (soft supervision is on the -log P scale).
BETAS = {"a0": (6.0,), "a1": (6.0, 4.0), "a2": (6.0,), "a2l": (6.0,), "a3": (6.0,), "blind": (6.0,)}  # blind: D19, A0 recipe


def fault_kind(spec, events):
    """Kind of fault of a0 read by the exact judge: refused (machine transition), never, deadline, other."""
    verdict = oracle.check(spec, Trace(events=tuple(events)))
    if verdict.valid:
        raise ValueError("a registry trace must be faulty")
    if verdict.violated == "transition":
        return "refused"
    prop = next(p for p in spec.properties if p.id() == verdict.violated)
    return "never" if isinstance(prop, Never) else "deadline" if isinstance(prop, RespondWithin) else "other"


def deadline(spec):
    return next(p.k for p in spec.properties if isinstance(p, RespondWithin))


def load_dev():
    """Frozen dev registries of step 1 (fingerprint checked) and their rules {rule_id: spec}."""
    registry = json.loads((STEP1 / "registry_dev.json").read_text())
    pairs = json.loads((STEP1 / "pairs_registry_dev.json").read_text())
    freeze = json.loads((STEP1 / "freeze.json").read_text())["splits"]["dev"]
    if STEP.fingerprint(registry) != freeze["fingerprint"] or len(registry) != freeze["traces"]:
        raise ValueError("dev registry differs from the step 1 freeze")
    want = {f: freeze["pairs"][f]["pairs"] for f in ("trigger", "response")}
    if {f: sum(p["field"] == f for p in pairs) for f in want} != want:
        raise ValueError("dev pair registry differs from the step 1 freeze")
    specs, rows = STEP.GuardedCorpus(ROOT / "data/corpus_j1").for_split(dataset.DEV)
    _, rules, _ = STEP.kept_sources(specs, rows, dataset.DEV)
    missing = {r["rule_id"] for r in registry} - set(rules)
    if missing:
        raise ValueError(f"{len(missing)} registry rules not rebuilt")
    return registry, pairs, rules


def load_fit(n_machines):
    """Smoke-test stand-in for load_dev (never dev): the frozen FIT registries of the first n FIT machines."""
    registry = json.loads((STEP1 / "registry_fit.json").read_text())
    keep = set(sorted({r["machine"] for r in registry})[:n_machines])
    registry = [r for r in registry if r["machine"] in keep]
    pairs = [p for p in json.loads((STEP1 / "pairs_registry_fit.json").read_text()) if p["machine"] in keep]
    specs, rows = STEP.GuardedCorpus(ROOT / "data/corpus_j1").for_split(dataset.FIT)
    _, rules, _ = STEP.kept_sources(specs, rows, dataset.FIT)
    return registry, pairs, rules


def load(args):
    return load_fit(args.fit_machines) if args.fit_machines else load_dev()


def swapped_rule(rules, cache, pair):
    key = pair["rule_id"], pair["field"], pair["swapped_rule_id"]
    if key not in cache:
        cache[key] = next(s for s in STEP.swapped_specs(rules[pair["rule_id"]], pair["field"])
                          if planning_hash(s) == pair["swapped_rule_id"])
    return cache[key]


def shard(items, part, parts):
    return [x for i, x in enumerate(items) if i % parts == part]


def _hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def d_record(d, a0, seconds):
    """Solver D run, compact: what G1, H4, measures 2-5 and the original H5 control need."""
    end = d.path[-1]
    return dict(success=d.success, optimal=d.optimal_success, outcome=d.outcome, d0=d.d0,
                hamming=_hamming(a0, end), steps=len(d.path) - 1, dead_ends=d.dead_end_count,
                first_dead_end=d.first_dead_end, valleys=d.valley_count, live=d.live_rounds,
                evaluations=d.evaluations, seconds=seconds,
                classes="".join({"useful": "u", "neutral": "n", "harmful": "h"}[r.neighbour_class]
                                if r.end != "valley" else "v" for r in d.rounds))


def b_record(g, seconds):
    return dict(success=g.success, optimal=g.optimal_success, opt_dead=g.first_optimality_dead_end,
                valid_dead=g.first_validity_dead_end, evaluations=g.evaluations, seconds=seconds)


def _memo(table_fn):
    seen = {}

    def f(a):
        a = tuple(a)
        if a not in seen:
            seen[a] = table_fn(a)
        return seen[a]
    return f


def read_rows(table_for, q_for, registry, rules, betas, h5=True):
    """One energy (table_for(spec, A) for D, q_for(spec, A) for B, None to skip B) on registry rows."""
    out = []
    for row in registry:
        spec = rules[row["rule_id"]]
        A = J._automaton(row["rule_id"], spec, row["length"])
        a0 = tuple(row["events"])
        rec = dict(id=row["id"], machine=row["machine"], k=row["k"], length=row["length"], half=row["half"],
                   delay=deadline(spec), fault=fault_kind(spec, a0))
        table = _memo(table_for(spec, A))
        t0 = time.perf_counter()
        rec["D"] = d_record(D.descend(table, A, a0), a0, time.perf_counter() - t0)
        if h5 and row["half"] == "X":  # H5 (A.7): exact path rates and detection energies, half X only
            exact = D.descend(D.exact_table(A), A, a0).path
            rec["exact_path"] = D.exact_path_rates(table, A, a0)
            rec["E_fault"] = float(table(a0)[0, A.index[a0[0]]])
            rec["E_repair"] = float(table(exact[-1])[0, A.index[exact[-1][0]]])
        if q_for is not None:
            rec["B"] = {}
            for beta in betas:
                t0 = time.perf_counter()
                g = D.round_grad(q_for(spec, A), A, a0, beta)
                rec["B"][str(beta)] = b_record(g, time.perf_counter() - t0)
        out.append(rec)
    return out


def read_pairs(table_for, pairs, by_id, rules):
    """G2: solver D under S' on each frozen pair; optimal under S comes from the registry read."""
    cache, out = {}, []
    for p in pairs:
        row = by_id[p["trace_id"]]
        spec = swapped_rule(rules, cache, p)
        A = J._automaton(p["swapped_rule_id"], spec, row["length"])
        a0 = tuple(row["events"])
        d = D.descend(table_for(spec, A), A, a0)
        if d.d0 != p["swapped_distance"]:
            raise ValueError("swapped distance differs from the frozen pair")
        out.append(dict(trace_id=p["trace_id"], swapped_rule_id=p["swapped_rule_id"], machine=p["machine"], field=p["field"],
                        optimal_swapped=d.optimal_success, success_swapped=d.success))
    return out


def load_model(path):
    payload = torch.load(path, weights_only=False, map_location="cpu")
    arm = payload["arm"]
    model = J.train._build_model(arm).cpu().double()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, arm, payload.get("selection")


def read_checkpoint(checkpoint, name, registry, pairs, rules, part=0, parts=1, no_b=False):
    """One checkpoint on given registries (dev here, the sealed set at step 6): the part file's content."""
    torch.set_num_threads(1)
    model, arm, selection = load_model(checkpoint)
    table_for = lambda spec, A: J.m3_table(model, spec, A, arm)
    q_for = lambda spec, A: J.m3_energy_q(model, spec, A, arm)
    by_id = {r["id"]: r for r in registry}
    kind = name.split("_s")[0]
    t0 = time.time()
    rows = read_rows(table_for, None if no_b else q_for, shard(registry, part, parts), rules, BETAS[kind])
    prs = read_pairs(table_for, shard(pairs, part, parts), by_id, rules)
    return dict(name=name, checkpoint=str(checkpoint), selection=selection, arm=arm, part=part, parts=parts,
                betas=BETAS[kind], seconds=time.time() - t0, rows=rows, pairs=prs)


def cmd_read(args):
    registry, pairs, rules = load(args)
    out = read_checkpoint(args.checkpoint, args.name, registry, pairs, rules, args.part, args.parts, args.no_b)
    _write(Path(args.out) / f"{args.name}_p{args.part}.json", out)


def read_controls(registry, pairs, rules, part=0, parts=1):
    by_id = {r["id"]: r for r in registry}
    rivals = {
        "exact": lambda spec, A: D.exact_table(A),
        "judge": lambda spec, A: D.judge_table(A),
        "e_beta6": lambda spec, A: (lambda a: dp.e_beta_table(A, a, 6.0)),
        "e_conf": lambda spec, A: (lambda st: (lambda a: energies.e_conf_table(st, a, A.alphabet)))(
            energies.spec_stepper(spec)),
    }
    t0 = time.time()
    sub = shard(registry, part, parts)
    out = {name: read_rows(f, None, sub, rules, (), h5=False) for name, f in rivals.items()}
    rnd = []
    for row in sub:
        spec = rules[row["rule_id"]]
        A = J._automaton(row["rule_id"], spec, row["length"])
        a0 = tuple(row["events"])
        rec = dict(id=row["id"], p_random=D.random_success_probability(A, a0))
        for label, beta in (("beta_S", dp.log_sat_size(A) + 1.0), ("6.0", 6.0)):
            g = D.round_grad(D.neg_log_p_torch(A), A, a0, beta)
            rec[f"B_exact_{label}"] = dict(success=g.success, optimal=g.optimal_success)
        rnd.append(rec)
    out["random_and_B_exact"] = rnd
    out["pairs_exact"] = read_pairs(lambda spec, A: D.exact_table(A), shard(pairs, part, parts), by_id, rules)
    out.update(part=part, parts=parts, seconds=time.time() - t0)
    return out


def cmd_controls(args):
    registry, pairs, rules = load(args)
    _write(Path(args.out) / f"controls_p{args.part}.json", read_controls(registry, pairs, rules, args.part, args.parts))


def cmd_time_fit(args):
    """Timing on FIT registry rows (never dev): seconds per row for D, H5 extras and B at beta 6."""
    torch.set_num_threads(1)
    registry = json.loads((STEP1 / "registry_fit.json").read_text())
    specs, rows = STEP.GuardedCorpus(ROOT / "data/corpus_j1").for_split(dataset.FIT)
    _, rules, _ = STEP.kept_sources(specs, rows, dataset.FIT)
    sample = random.Random(args.seed).sample(registry, args.rows)
    for r in sample:
        r["half"] = "X"
    model, arm, _ = load_model(args.checkpoint)
    t0 = time.time()
    recs = read_rows(lambda s, A: J.m3_table(model, s, A, arm), lambda s, A: J.m3_energy_q(model, s, A, arm),
                     sample, rules, (6.0,))
    total = time.time() - t0
    _write(Path(args.out), dict(rows=len(sample), seconds=total, per_row=total / len(sample),
                                d_seconds=sum(r["D"]["seconds"] for r in recs) / len(recs),
                                b_seconds=sum(r["B"]["6.0"]["seconds"] for r in recs) / len(recs),
                                k=[r["k"] for r in recs]))


def cmd_analyse(args):
    from constrained_trace_ebm import jalon2_read
    required = (json.loads((STEP1 / "freeze.json").read_text())["g2_required"] if not args.smoke
                else {"trigger": True, "response": True})
    _write(Path(args.out), jalon2_read.analyse(args.dir, required))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")
    print(f"wrote {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("read")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", required=True, help="arm_sSEED, e.g. a2l_s1 (arm sets the B betas)")
    p.add_argument("--no-b", action="store_true")
    c = sub.add_parser("controls")
    for q in (p, c):
        q.add_argument("--out", required=True)
        q.add_argument("--part", type=int, default=0)
        q.add_argument("--parts", type=int, default=1)
        q.add_argument("--fit-machines", type=int, default=0, help="smoke test on N FIT machines instead of dev")
    t = sub.add_parser("time-fit")
    t.add_argument("--checkpoint", required=True)
    t.add_argument("--rows", type=int, default=12)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", required=True)
    a = sub.add_parser("analyse")
    a.add_argument("--dir", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--smoke", action="store_true", help="FIT smoke test: G2 required for both fields")
    args = parser.parse_args(argv)
    {"read": cmd_read, "controls": cmd_controls, "time-fit": cmd_time_fit, "analyse": cmd_analyse}[args.command](args)


if __name__ == "__main__":
    main()

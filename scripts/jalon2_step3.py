"""Milestone 2, step 3: fit test of the arms A1, A2, A3 and the rule-blind control (FIT machines only).

    .venv/bin/python scripts/jalon2_step3.py fit-test --arm a1 --machines 2 --steps 200 --seed 0 --out DIR

Takes the N first FIT machines in hash order that also have rows in results/jalon2/step1/registry_fit.json,
trains from the milestone 1 weights (seed i -> seed i), writes the jsonl log, a json summary and the checkpoint.
Nothing else is launched. No dev, test_structural or sealed file is named here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import torch

from constrained_trace_ebm import jalon1_r1 as R, jalon2_arms as J
from constrained_trace_ebm.dataset import FIT, load_corpus

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("a1", "a2", "a2l", "a3", "blind_a1", "blind_a2", "blind_a2l", "blind_a3")
INIT = ROOT / "results/jalon1/r1_train"


def fit_test(args):
    blind = args.arm.startswith("blind_")
    kind = args.arm.removeprefix("blind_")
    ladder = kind == "a2l"  # D20: A2-ladder is A2 with the rungs of an exact repair
    kind = "a2" if ladder else kind
    base = "m3s_blind" if blind else "m3s"
    torch.set_num_threads(1)
    # A2 starts from A1 (protocol, « Les façons d'entraîner »): pass --init <folder of the A1 checkpoints>.
    init = Path(args.init) if args.init else INIT
    if kind == "a2":
        if not args.init:
            raise SystemExit("a2 starts from A1: give --init <folder of this script's A1 output>")
        init = init / f"{'blind_' if blind else ''}a1_s{args.seed}.pt"  # this script's A1 checkpoint, same seed
    corpus = load_corpus(ROOT / "data/corpus_j1")
    registry = [r for r in json.loads((ROOT / "results/jalon2/step1/registry_fit.json").read_text())]
    fit = {h for h, root in corpus.roots.items() if root.tuning_split == FIT}
    machines = sorted(fit & {r["machine"] for r in registry})[:args.machines]
    chosen = set(machines)
    data = ROOT / "data/corpus_j1"
    fit_rows = lambda name: [r for r in json.loads((data / name).read_text())["traces"]
                             if r["split"] == FIT and r["fsm_hash"] in chosen]
    rows_r1, rows_e = fit_rows("option_e_r1.json"), fit_rows("option_e.json")
    registry = [r for r in registry if r["machine"] in chosen]
    _, rules = J.source_rules(corpus, rows_e)
    rng = random.Random(args.seed)
    j1 = R.examples(corpus, rows_r1, machines=chosen)
    new, soft, collect = [], None, None
    if kind in ("a1", "a2"):
        new = J.a1_pairs(corpus, rows_e, rng)
    if kind == "a2" and args.phases > 1:
        collect = J.a2_collector(corpus, registry, base, rules, args.seed, args.a2_rows, ladder)
    if kind == "a2":  # the first collection, with the starting weights
        start = J.load_init(base, base, init, args.seed)
        first, counts = J.a2_round(start, corpus, rng.sample(registry, min(args.a2_rows, len(registry))),
                                   base, rng, rules, ladder)
        new += first
        print(json.dumps({"first_collection": counts}), flush=True)
    soft_counts = None
    if kind == "a3":
        soft, soft_counts = J.a3_soft(corpus, registry, rng, rules=rules, n=args.soft_n)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.arm}{args.tag}_s{args.seed}"
    with (out / f"progress_{stem}.jsonl").open("w") as stream:
        def log(point):
            stream.write(json.dumps(point) + "\n")
            stream.flush()
            print(json.dumps(point), flush=True)
        _, summary = J.train_arm(corpus, rows_r1, base, base, init, j1, new or None, soft, steps=args.steps,
                                 share=args.share, soft_weight=args.soft_weight, seed=args.seed, log=log,
                                 checkpoint=out / f"{stem}.pt", rules=rules, phases=args.phases, collect=collect,
                                 balance_new=args.balance_new, margin_new=args.margin_new)
    summary.update(init=str(init), machines=machines, n_registry_rows=len(registry), n_a1_or_a2=len(new), soft_counts=soft_counts,
                   arm_name=args.arm)
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def fit_descend(args):
    """Solver D (or B, `--solver b`) with a checkpoint's M3 on a fixed sample of FIT registry rows (same rows for every checkpoint):
    success (budget T) and optimal success (budget d_S) per k. A fit-side diagnostic of step 3; no dev."""
    from collections import defaultdict
    torch.set_num_threads(1)
    corpus = load_corpus(ROOT / "data/corpus_j1")
    registry = json.loads((ROOT / "results/jalon2/step1/registry_fit.json").read_text())
    fit = {h for h, root in corpus.roots.items() if root.tuning_split == FIT}
    machines = sorted(fit & {r["machine"] for r in registry})[args.skip:args.skip + args.machines]
    chosen = set(machines)
    rows_e = [r for r in json.loads((ROOT / "data/corpus_j1/option_e.json").read_text())["traces"]
              if r["split"] == FIT and r["fsm_hash"] in chosen]
    _, rules = J.source_rules(corpus, rows_e)
    registry = sorted((r for r in registry if r["machine"] in chosen), key=lambda r: r["id"])
    sample = random.Random(args.sample_seed).sample(registry, min(args.rows, len(registry)))
    payload = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    arm = payload["arm"]
    model = J.train._build_model(arm).cpu().double()
    model.load_state_dict(payload["state_dict"])
    by_k = defaultdict(lambda: defaultdict(int))
    for row in sample:
        J._require_fit(corpus, row["machine"])
        spec = rules[row["rule_id"]]
        A = J._automaton(row["rule_id"], spec, row["length"])
        cell = by_k[row["k"]]
        cell["n"] += 1
        if args.solver == "b":  # solver B (one rounding pass, beta fixed), protocol A.2
            d = J.D.round_grad(J.m3_energy_q(model, spec, A, arm), A, tuple(row["events"]), args.beta)
            cell["success"] += d.success
            cell["optimal"] += d.optimal_success
            cell["optimality_dead_end_rows"] += d.first_optimality_dead_end is not None
            continue
        d = J.D.descend(J.m3_table(model, spec, A, arm), A, tuple(row["events"]))
        cell["success"] += d.success
        cell["optimal"] += d.optimal_success
        cell[d.outcome] += 1
        cell["dead_end_rows"] += d.dead_end_count > 0
    out = {"checkpoint": str(args.checkpoint), "solver": args.solver, "beta": args.beta, "arm": arm, "machines": len(machines), "skip": args.skip, "rows": len(sample),
           "sample_seed": args.sample_seed, "by_k": {k: dict(v) for k, v in sorted(by_k.items())}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fit-test")
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--machines", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--init", help="checkpoint folder (default: milestone 1 r1_train); required for a2 (A1 output)")
    p.add_argument("--share", type=float, default=0.5)
    p.add_argument("--balance-new", action="store_true", help="new-pair batches draw a1 or a2 uniformly")
    p.add_argument("--margin-new", type=float, default=0.5, help="margin of the new-pair batches")
    p.add_argument("--tag", default="", help="suffix of the output names")
    p.add_argument("--phases", type=int, default=1)
    p.add_argument("--soft-weight", type=float, default=1.0)
    p.add_argument("--a2-rows", type=int, default=16, help="registry rows per A2 collection phase")
    p.add_argument("--soft-n", type=int, default=256, help="soft traces drawn for A3")
    q = sub.add_parser("fit-descend")
    q.add_argument("--checkpoint", required=True)
    q.add_argument("--machines", type=int, default=32)
    q.add_argument("--rows", type=int, default=400)
    q.add_argument("--skip", type=int, default=0, help="skip the first fit machines (32: those of the fit test)")
    q.add_argument("--sample-seed", type=int, default=20261125)
    q.add_argument("--solver", choices=("d", "b"), default="d")
    q.add_argument("--beta", type=float, default=6.0, help="solver B only (protocol: 6; a beta in {1, 2, 4, 6} on fit)")
    q.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "fit-test":
        fit_test(args)
    elif args.command == "fit-descend":
        fit_descend(args)


if __name__ == "__main__":
    main()

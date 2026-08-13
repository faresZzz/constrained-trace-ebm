"""Console script entry point (`ctebm`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from constrained_trace_ebm import claims, evaluation, pilot, train
from constrained_trace_ebm.audit import run_all_audits
from constrained_trace_ebm.corpus import build_corpus
from constrained_trace_ebm.traces import FAMILIES, DatasetStats, Record, build_dataset, t2_near_miss_signature, t3_trigger_stats

_TIERS = ("pos", "t1", "t2", "t3")


def _print_regime_breakdown(records: list[Record]) -> None:
    print("\n  regime breakdown (easy = freely-sampled positives, matched = twin pairs, "
          "unmatched = no twin by design):")
    for regime in ("easy", "matched", "unmatched"):
        n = sum(1 for r in records if r.regime == regime)
        n_pos = sum(1 for r in records if r.regime == regime and r.label == 1)
        n_neg = n - n_pos
        print(f"    {regime:<10} total={n:<5} positive={n_pos:<5} negative={n_neg}")


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _print_leak_report(records: list[Record]) -> None:
    """The matched-pair leak check OBJECTIFS.md §6 requires visible in the CLI:
    does the steering procedure leave a fingerprint beyond the property
    violation itself? Compares negatives against their twins, not against the
    freely-sampled ("easy") positives -- that comparison is exactly what
    motivated the matched-positive regime in the first place.
    """
    print("\n  leak check (matched regime only -- negative vs twin, same steering procedure):")

    t2 = [r for r in records if r.tier == "t2" and r.regime == "matched"]
    if t2:
        neg = [r for r in t2 if r.label == 0]
        twin = [r for r in t2 if r.label == 1]
        neg_rate = _mean([float(t2_near_miss_signature(r.spec, r.trace)) for r in neg])
        twin_rate = _mean([float(t2_near_miss_signature(r.spec, r.trace)) for r in twin])
        print(f"    T2 near-miss rate (one legal step from forbidden): negative={neg_rate:.0%}  twin={twin_rate:.0%}")

    t3 = [r for r in records if r.tier == "t3" and r.regime == "matched"]
    if t3:
        neg = [r for r in t3 if r.label == 0]
        twin = [r for r in t3 if r.label == 1]
        neg_stats = [t3_trigger_stats(r.spec, r.trace) for r in neg]
        twin_stats = [t3_trigger_stats(r.spec, r.trace) for r in twin]
        neg_count = _mean([c for c, _ in neg_stats])
        twin_count = _mean([c for c, _ in twin_stats])
        neg_run = _mean([run for _, run in neg_stats])
        twin_run = _mean([run for _, run in twin_stats])
        print(
            f"    T3 trigger count / longest run: negative={neg_count:.2f}/{neg_run:.2f}  "
            f"twin={twin_count:.2f}/{twin_run:.2f}"
        )


def _print_data_summary(records: list[Record], stats: DatasetStats, seed: int) -> None:
    total = len(records)
    n_negative = stats.n_t1 + stats.n_t2 + stats.n_t3
    # Count labels from the records themselves: `stats.n_positive` counts only the
    # freely-sampled positives, so it under-reports once twin positives exist.
    n_positive = sum(1 for r in records if r.label == 1)
    n_twin = n_positive - stats.n_positive
    print(f"ctebm dataset summary (seed={seed})")
    print(f"  total records:        {total}")
    print(f"  positive:             {n_positive}  (easy={stats.n_positive}, twins={n_twin})")
    print(f"  negative:             {n_negative}  (t1={stats.n_t1}, t2={stats.n_t2}, t3={stats.n_t3})")
    if total:
        print(f"  positive fraction:    {n_positive / total:.2%}")
    print(f"  mean trace length:    {stats.mean_length:.2f}")
    print(
        "  retries per tier:     "
        f"pos={stats.retries.get('pos', 0)} t1={stats.retries.get('t1', 0)} "
        f"t2={stats.retries.get('t2', 0)} t3={stats.retries.get('t3', 0)}"
    )
    print(
        "  dropped per tier:     "
        f"pos={stats.dropped.get('pos', 0)} t1={stats.dropped.get('t1', 0)} "
        f"t2={stats.dropped.get('t2', 0)} t3={stats.dropped.get('t3', 0)}"
    )
    print(f"  T3 violation_index != corrupted_index: {stats.t3_index_mismatch} / {stats.n_t3}")

    print("\n  tier x family cross-table, twins included (no tier should be confounded with a single family):")
    header = "    " + "tier".ljust(6) + "".join(f.rjust(16) for f in FAMILIES)
    print(header)
    for tier in _TIERS:
        row = "    " + tier.ljust(6)
        for family in FAMILIES:
            row += str(stats.cross_table.get((tier, family), 0)).rjust(16)
        print(row)

    _print_regime_breakdown(records)
    _print_leak_report(records)


def _print_audit_report(result: dict) -> bool:
    """Print every gate's outcome, then the descriptive C3 decoy-balance audit
    separately (PROTOCOL.md §4.5: a tolerance breach there downgrades C3, it
    never fails this command). Returns `result["ok"]`, the caller's exit
    signal."""
    print("\nctebm data --audit (Rock 2 audit gates, PLAN.md/PROTOCOL.md)")
    for name, gate in result["gates"].items():
        print(f"  [{'PASS' if gate.passed else 'FAIL'}] {name}")
        for key, value in gate.report.items():
            print(f"      {key}: {value}")
        for failure in gate.failures:
            print(f"      FAILURE: {failure}")

    c3 = result["c3_decoy_balance"]
    c3_status = "PASS" if c3.passed else "FAIL -- descriptive only, does NOT fail this command (PROTOCOL.md §4.5)"
    print(f"  [{c3_status}] c3_decoy_balance")
    for key, value in c3.report.items():
        print(f"      {key}: {value}")
    for note in c3.failures:
        print(f"      NOTE (C3 downgraded to descriptive): {note}")
        print("      -> C3 is reported as descriptive only: no global-vs-local claim is made this run.")

    print(f"\naudit: {'PASS' if result['ok'] else 'FAIL'}")
    return result["ok"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ctebm")
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser("data", help="build a dataset for a seed and print a summary")
    data_parser.add_argument("--seed", type=int, default=0)
    data_parser.add_argument("--n-per-tier", type=int, default=25)
    data_parser.add_argument("--length", type=int, default=14)
    data_parser.add_argument(
        "--audit",
        action="store_true",
        help=(
            "audits the LEGACY v1 generator's own output (corpus.build_corpus), NOT the frozen corpus "
            "this project actually trains and evaluates on -- that legacy generator splits at the spec "
            "level, which violates R6; see 'ctebm eval' for the frozen corpus (data/corpus_v2/). Builds "
            "corpus.build_corpus and runs every Rock 2 audit gate: pair coupling contract, split x tier "
            "completeness (zero safety_hash overlap, MIN_HELDOUT_SPECS=30 per headline stratum), "
            "C1-int/C4/C6 feasibility. Exits non-zero on any hard failure. The C3 decoy-balance audit "
            "is always printed but never fails this command by itself -- a tolerance breach only "
            "downgrades C3 to descriptive (PROTOCOL.md §4.5), it is not a corpus defect."
        ),
    )
    data_parser.add_argument(
        "--corpus-min-train", type=int, default=None, help="override corpus.build_corpus's min_train (testing only)"
    )
    data_parser.add_argument(
        "--corpus-min-test-structural",
        type=int,
        default=None,
        help="override corpus.build_corpus's min_test_structural (testing only)",
    )

    pilot_parser = subparsers.add_parser(
        "pilot",
        help=(
            "run the fixed-task L2 optimisation pilot (R3.0b) on the fit split only and write "
            "results/pilot_l2.json. Calibrates the PROTOCOL.md §6.2 search protocol; touches no L3 "
            "model and reads no structural-test quantity (R9)."
        ),
    )
    pilot_parser.add_argument("--per-cell", type=int, default=pilot.INSTANCES_PER_CELL)
    pilot_parser.add_argument("--out", type=Path, default=pilot.DEFAULT_OUTPUT)

    train_parser = subparsers.add_parser(
        "train",
        help=(
            "train L3 and its event-only control: 8 grid points at seed 0 per arm, then the winner "
            "at seeds 1 and 2. --preflight validates everything without taking an optimiser step and "
            "creates no checkpoint (it does not cross M4)."
        ),
    )
    train_parser.add_argument(
        "--preflight",
        action="store_true",
        help="validate artifacts, hashes, splits and capacities, then exit without training",
    )
    train_parser.add_argument("--checkpoint-dir", type=Path, default=train.DEFAULT_CHECKPOINT_DIR)
    train_parser.add_argument("--out", type=Path, default=train.RUNS_PATH)

    eval_parser = subparsers.add_parser(
        "eval",
        help=(
            "score the six HEAD checkpoints (2 arms x 3 seeds, selected via training_runs.json's "
            "winning_grid_index) against the frozen test_structural split, at full trace length -- "
            "writes results/detection.csv (C1) and results/intervention.csv (C1-int, global arm only), "
            "each with a run_config.json provenance record. Refuses to run on a stale checkpoint, a "
            "corpus/checkpoint artifact-hash mismatch, or any train/eval split or proximity-cluster "
            "overlap. Then reads those registries back -- and nothing else, no checkpoint and no "
            "corpus -- to write results/claims_rock3.json with the C1 and C1-int verdicts. "
            "--claims-only skips the scoring and recomputes the verdicts from the CSVs already on "
            "disk, which is also how the registries are shown to contain enough to reproduce the "
            "headline numbers."
        ),
    )
    eval_parser.add_argument("--checkpoint-dir", type=Path, default=train.DEFAULT_CHECKPOINT_DIR)
    eval_parser.add_argument("--results-dir", type=Path, default=evaluation.DEFAULT_RESULTS_DIR)
    eval_parser.add_argument(
        "--claims-only",
        action="store_true",
        help="recompute C1/C1-int from the existing CSVs without rescoring anything",
    )

    args = parser.parse_args(argv)

    if args.command == "train":
        if args.preflight:
            report = train.preflight()
            for key, value in report.items():
                print(f"  {key:34s} {value}")
            print("\n  preflight only -- no optimiser step taken, no checkpoint written, M4 not crossed")
            return
        record = train.run_all(checkpoint_dir=args.checkpoint_dir, out=args.out)
        for arm, summary in record["arms"].items():
            print(f"\n{arm}: winning grid point {summary['winning_grid_index']} {summary['winning_grid_point']}")
            for checkpoint in summary["checkpoints"]:
                print(
                    f"    seed {checkpoint['model_seed']}  dev={checkpoint['best_dev_accuracy']:.4f}  "
                    f"{checkpoint['checkpoint_sha256'][:12]}"
                )
        print(f"\nwritten: {args.out}")
        return

    if args.command == "eval":
        if not args.claims_only:
            summary = evaluation.run_evaluation(checkpoint_dir=args.checkpoint_dir, results_dir=args.results_dir)
            detection, intervention = summary["detection"], summary["intervention"]
            print(f"ctebm eval -- detection: {detection['rows']}/{detection['expected_rows']} rows")
            for arm, seeds in detection["point_estimates"].items():
                for seed, value in sorted(seeds.items()):
                    pooled = detection["pooled_point_estimates"][arm][seed]
                    print(f"    {arm:11s} seed {seed}  FSM-macro AUROC = {value:.4f}  (pooled = {pooled:.4f})")
            print(f"  min_heldout_fsms: {detection['min_heldout_fsms']}")
            print(f"\n  intervention: {intervention['rows']}/{intervention['expected_rows']} rows")
            print(f"    flip rate (global arm) = {intervention['flip_rate']:.4f}")
            print(f"\nwritten: {args.results_dir / 'detection.csv'}, {args.results_dir / 'intervention.csv'}")

        # The verdicts are computed from the CSVs alone -- no checkpoint, no corpus. PLAN.md's Rock 3
        # proof is `ctebm train --seeds 0-2 && ctebm eval`, so that command has to end in a verdict;
        # leaving it at "two files were written" would let the proof pass while nothing was decided.
        verdicts = claims.run_claims(results_dir=args.results_dir)
        print()
        for key in ("c1", "c1_int"):
            v = verdicts[key]
            print(f"  {v['claim']:7s} success={v['success']}")
            print(f"    {v['verdict_text']}")
        gap = verdicts["reproduction_check"]["max_abs_reproduction_gap"]
        print(f"\n  max |scored - recomputed-from-CSV| = {gap}")
        print(f"  written: {args.results_dir / 'claims_rock3.json'}")
        return

    if args.command == "pilot":
        record = pilot.run_pilot(per_cell=args.per_cell)
        path = pilot.write_pilot(record, args.out)
        summary = record["summary"]
        print(f"L2 optimisation pilot -- {summary['total_runs']} runs over {summary['instances']} instances")
        print(f"  split used            : {record['provenance']['split_used']}")
        print(f"  held-out reads        : {summary['heldout_instances_read']}")
        print(f"  d_opt histogram       : {summary['d_opt_histogram']}")
        for arm, stats in summary["per_arm"].items():
            print(
                f"  {arm:22s} FEU={stats['feu_spent_values']} non-finite={stats['nonfinite_evals_total']} "
                f"improving-runs={stats['runs_with_any_improving_step']}/{stats['runs']} "
                f"mean-steps={stats['mean_steps_improved']:.1f} repaired={stats['repaired']}/{stats['runs']} "
                f"({stats['repair_rate']:.3f})"
            )
        print(f"  written               : {path}")
        return

    if args.command == "data":
        records, stats = build_dataset(seed=args.seed, n_per_tier=args.n_per_tier, length=args.length)
        _print_data_summary(records, stats, args.seed)

        if args.audit:
            corpus_kwargs: dict = {"seed": args.seed}
            if args.corpus_min_train is not None:
                corpus_kwargs["min_train"] = args.corpus_min_train
            if args.corpus_min_test_structural is not None:
                corpus_kwargs["min_test_structural"] = args.corpus_min_test_structural
            built_corpus = build_corpus(**corpus_kwargs)
            result = run_all_audits(records, stats, built_corpus)
            if not _print_audit_report(result):
                sys.exit(1)


if __name__ == "__main__":
    main()

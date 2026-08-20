"""Score R-d's rung checkpoints, one detection registry per rung.

Declared in docs/rd-learning-curve-prereg.md §5.7 before the first rung was
scored: five rungs cannot share one file (`claims._DETECTION_KEY` has no rung
axis and `_load_rows` rejects duplicate keys), and widening the header would
break every read of the published `results/detection.csv`. So: one file per
rung, header identical to the frozen §7 schema.

Each rung checkpoint carries the config hash of ITS OWN budget, so the
stale-checkpoint guard is handed the matching config per rung -- which is what
the `frozen=` injection exists for.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from constrained_trace_ebm import config, evaluation

RD = Path("results/rd15k")
RUNGS = (1500, 3000, 6000, 10000, 15000)


def main() -> int:
    runs = json.loads((RD / "training_runs.json").read_text())
    staging = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".rung_staging")

    for rung in RUNGS:
        work = staging / f"rung{rung}"
        ckpt_dir = work / "checkpoints"
        if work.exists():
            shutil.rmtree(work)
        ckpt_dir.mkdir(parents=True)

        for arm, entry in runs["arms"].items():
            g = entry["winning_grid_index"]
            for seed in config.MODEL_SEEDS:
                src = RD / "checkpoints" / f"{arm}_g{g}_s{seed}_rung{rung}.pt"
                if not src.exists():
                    print(f"STOP: {src} missing")
                    return 1
                shutil.copy(src, ckpt_dir / f"{arm}_g{g}_s{seed}.pt")
        (work / "training_runs.json").write_text(json.dumps(runs, indent=2, sort_keys=True))

        frozen = config.FrozenConfig(training_budget_steps=rung)
        print(f"\n=== rung {rung} (config_hash {frozen.config_hash()[:12]}) ===", flush=True)
        evaluation.run_evaluation(checkpoint_dir=ckpt_dir, results_dir=work, frozen=frozen)

        from constrained_trace_ebm import claims
        verdicts = claims.run_claims(results_dir=work)

        shutil.copy(work / "detection.csv", RD / f"detection_rung{rung}.csv")
        shutil.copy(work / "detection.run_config.json", RD / f"detection_rung{rung}.run_config.json")
        (RD / f"claims_rung{rung}.json").write_text(json.dumps(verdicts, indent=2, sort_keys=True) + "\n")

        c1, c3 = verdicts["c1"], verdicts["c3"]
        print(f"  C1  global={c1['arms']['global']['point_estimate']:.6f} "
              f"LB={c1['arms']['global']['lower_bound']:.6f} "
              f"| event_only={c1['arms']['event_only']['point_estimate']:.6f} "
              f"| gain={c1['point_gain_global_minus_event_only']:+.6f} success={c1['success']}")
        print(f"  C1-int point={verdicts['c1_int']['point_estimate']:.6f} "
              f"LB={verdicts['c1_int']['lower_bound']:.6f}")
        d = c3["delta_global_minus_local_window"]
        print(f"  C3  delta={d['point_estimate']:+.6f} LB={d['lower_bound']:+.6f} "
              f"| per-tier " + " ".join(f"{t}={c3['per_tier'][t]['delta']:+.6f}" for t in ("t1","t2","t3")),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

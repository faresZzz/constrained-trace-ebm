"""R3.0b: the fixed-task L2 optimisation pilot (`PLAN.md`, "Preregistration
order"; `MASTER-plan.md` rule R9).

**What this is, and what it can no longer be.** `PROTOCOL.md` §6.2 freezes the
numbers that govern every search arm -- Adam at `lr = 0.1` for 100 steps, softmax
renormalisation at `tau = 0.5`, radius projection, `FEU = 300`. Those numbers were
supposed to come out of a train/dev pilot run *before* the `pre-registration`
tag. That pilot never ran. Post-tag, this one cannot *choose* them any more; it
can only establish that they are **executable and non-degenerate**, and, where
they are not, force the revision into the open under R1 instead of letting a dead
optimiser look healthy.

**Declared scope, so that nobody has to guess it later.**

- `task = repair` only. Planning (`pi_plan`, §6.2) shares this optimiser and is
  measured in Rock 5, where it is the claim rather than the calibration.
- Arms: `random` and `gradient`. The random arm is here because "the gradient
  moved" is not interpretable without a null **at equal budget**; it is the
  cheapest honest reference and costs ten lines.
- **CEM is deliberately not run here**, and this is recorded rather than left
  silent: its population/elite/smoothing constants are C5 *comparator*
  parameters, so running all three arms now would be C5 rehearsed on train data
  -- calibrating against a result instead of calibrating a protocol (R10).
- Objective: L2's `-log P`. No L3 is involved; none exists at pilot time.
- **`fit` split only** -- strictly inside R9's "train/dev", and more conservative
  than R9 requires, so that §4.6's `dev` selection split stays untouched by
  anything this pilot sees.

**Why hard-candidate scoring here is oracle-equivalent, and why that is fine.**
L2 is exact, so `-log P` of a *discrete* candidate is `0.0` when it satisfies the
spec and `+inf` when it does not. §6.2 warns that using L1 for selection would
make a sampling arm "covertly oracle-guided"; for the L2 objective the
equivalence is not covert but structural -- it is what exactness means. It does
not carry to L3, whose energy is a learned surrogate, and L3 is the arm C5
actually claims. Stated here so that a reader of the pilot's success rates knows
what they are reading.

**What is measured**, and what a caller should assert on: FEU spent per arm
(exactly 300), non-finite objective evaluations (the silent-flatline hazard
documented in `optim.py`), improving steps, final Hamming distance from the
start, and oracle-verified repair success -- L1 consulted **only** on the final
snapped candidate.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from constrained_trace_ebm import dataset, optim
from constrained_trace_ebm.dataset import FIT, FrozenCorpus
from constrained_trace_ebm.fsm import Trace
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.search import min_hamming_repair
from constrained_trace_ebm.validate import ValidationError

# The pilot's own frozen constants. Instances per (tier, horizon) cell and search
# seeds per (instance, arm) are declared here rather than passed in, so that the
# emitted record cannot be the third run of a sweep that reported the best one.
INSTANCES_PER_CELL = 4
SEARCH_SEEDS = (0, 1, 2)  # PROTOCOL.md §6.2: three independent search seeds per instance x arm
PILOT_SEED_BASE = 20260812

ARMS: tuple[str, ...] = ("random", "gradient/sharpening", "gradient/bounded")

DEFAULT_OUTPUT = Path("results/pilot_l2.json")


@dataclass(frozen=True)
class PilotRun:
    """One (instance, arm, search seed) row."""

    pair_hash: str
    fsm_hash: str
    tier: str
    horizon: int
    arm: str
    search_seed: int
    d_opt: int
    feu_spent: int
    nonfinite_evals: int
    steps_improved: int
    initial_objective: float
    best_soft_objective: float
    hamming_from_start: int
    repaired: bool  # oracle-verified, final snapped candidate only


def select_instances(corpus: FrozenCorpus, per_cell: int = INSTANCES_PER_CELL) -> tuple:
    """A deterministic, outcome-blind, stratified draw from the `fit` split.

    Sorted by `pair_hash` and truncated per `(tier, horizon)` cell: the order is
    a property of the frozen corpus, so the same instances come out on every
    machine and every rerun, and no instance can be swapped after its result is
    known.
    """
    by_cell: dict[tuple[str, int], list] = defaultdict(list)
    for pair in corpus.pairs_for_tuning_split(FIT):
        by_cell[(pair.tier, pair.horizon)].append(pair)

    selected = []
    for cell in sorted(by_cell):
        ordered = sorted(by_cell[cell], key=lambda p: p.pair_hash)
        if len(ordered) < per_cell:
            raise ValidationError(f"select_instances: cell {cell} holds {len(ordered)} pairs, need {per_cell}")
        selected.extend(ordered[:per_cell])
    return tuple(selected)


def _assert_no_heldout_access(instances) -> None:
    """R9, enforced rather than asserted in prose. The pilot must not read any
    quantity of the structural test split; this is the check that makes the
    claim `test access = 0` mean something."""
    offenders = [p.pair_hash for p in instances if p.tuning_split != FIT]
    if offenders:
        raise ValidationError(f"pilot read {len(offenders)} non-fit instance(s): {offenders[:3]}")


def _run_arm(spec, a0, arm: str, seed: int) -> optim.SearchOutcome:
    import random as _random

    rng = _random.Random(PILOT_SEED_BASE + seed)
    if arm == "random":
        return optim.random_repair(spec, a0, rng)
    if arm == "gradient/sharpening":
        return optim.gradient_repair(spec, a0, rng, renorm="sharpening")
    if arm == "gradient/bounded":
        return optim.gradient_repair(spec, a0, rng, renorm="bounded")
    raise ValidationError(f"unknown arm {arm!r}")


def run_pilot(corpus: FrozenCorpus | None = None, *, per_cell: int = INSTANCES_PER_CELL) -> dict:
    """Run every (instance x arm x search seed) cell and return the record."""
    corpus = corpus if corpus is not None else dataset.load_corpus()
    instances = select_instances(corpus, per_cell)
    _assert_no_heldout_access(instances)

    runs: list[PilotRun] = []
    for pair in instances:
        # d_opt is 1 by construction -- `positive` is an oracle-valid trace at
        # Hamming distance exactly 1 -- but it is *measured* here rather than
        # assumed, because "the corpus guarantees it" is precisely the kind of
        # inherited belief this project keeps finding to be one revision stale.
        repair = min_hamming_repair(pair.spec, pair.negative)
        if repair is None:
            raise ValidationError(f"pilot: no repair exists for pair {pair.pair_hash}")
        d_opt = repair[1]
        for arm in ARMS:
            for seed in SEARCH_SEEDS:
                outcome = _run_arm(pair.spec, pair.negative, arm, seed)
                runs.append(
                    PilotRun(
                        pair_hash=pair.pair_hash,
                        fsm_hash=pair.fsm_hash,
                        tier=pair.tier,
                        horizon=pair.horizon,
                        arm=arm,
                        search_seed=seed,
                        d_opt=d_opt,
                        feu_spent=outcome.feu_spent,
                        nonfinite_evals=outcome.nonfinite_evals,
                        steps_improved=outcome.steps_improved,
                        initial_objective=outcome.initial_objective,
                        best_soft_objective=outcome.best_soft_objective,
                        hamming_from_start=outcome.hamming_from_start,
                        repaired=check(pair.spec, Trace(events=outcome.events)).valid,
                    )
                )

    return {
        "provenance": _provenance(corpus, instances),
        "summary": summarise(runs),
        "runs": [asdict(run) for run in runs],
    }


def _histogram(values) -> dict[str, int]:
    """Counts keyed by `str`, not `int`. JSON has no integer keys, so an `int`-keyed
    histogram survives `write_pilot` but not the read back -- and the reproduction
    check in `tests/test_pilot.py` compares the committed summary against one
    recomputed from the committed rows. Keeping the key type JSON-native is what
    makes that comparison exact rather than approximate."""
    return {str(k): v for k, v in sorted(Counter(values).items())}


def summarise(runs: list[PilotRun]) -> dict:
    """Per-arm aggregates. Every number a gate line needs, and nothing shaped
    like a claim -- this pilot measures a protocol, not a result."""
    per_arm: dict[str, dict] = {}
    for arm in ARMS:
        rows = [r for r in runs if r.arm == arm]
        improving = [r for r in rows if r.steps_improved > 0]
        per_arm[arm] = {
            "runs": len(rows),
            "feu_spent_values": sorted({r.feu_spent for r in rows}),
            "nonfinite_evals_total": sum(r.nonfinite_evals for r in rows),
            "runs_with_any_improving_step": len(improving),
            "mean_steps_improved": (sum(r.steps_improved for r in rows) / len(rows)) if rows else 0.0,
            "repaired": sum(1 for r in rows if r.repaired),
            "repair_rate": (sum(1 for r in rows if r.repaired) / len(rows)) if rows else 0.0,
            "hamming_from_start": _histogram(r.hamming_from_start for r in rows),
        }
    return {
        "instances": len({r.pair_hash for r in runs}),
        "fsm_roots": len({r.fsm_hash for r in runs}),
        "search_seeds": len(SEARCH_SEEDS),
        "total_runs": len(runs),
        "d_opt_histogram": _histogram(r.d_opt for r in runs),
        "heldout_instances_read": 0,
        "per_arm": per_arm,
    }


def _provenance(corpus: FrozenCorpus, instances) -> dict:
    """`PROTOCOL.md` §7: a record without its provenance is not a result."""
    manifest = corpus.manifest
    payload = json.dumps(
        {k: manifest[k] for k in ("seed", "schema_version", "materialized_file_hashes")},
        sort_keys=True,
    )
    return {
        "git_commit": _git_commit(),
        "corpus_manifest_git_commit": manifest["git_commit"],
        "corpus_seed": manifest["seed"],
        "corpus_identity_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "split_used": FIT,
        "instances_per_cell": INSTANCES_PER_CELL,
        "search_seeds": list(SEARCH_SEEDS),
        "pilot_seed_base": PILOT_SEED_BASE,
        "arms": list(ARMS),
        "instance_pair_hashes": [p.pair_hash for p in instances],
        "protocol_sections": ["6.1", "6.2"],
    }


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):  # pragma: no cover - not a git checkout
        return "unknown"


def write_pilot(record: dict, path: Path = DEFAULT_OUTPUT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path

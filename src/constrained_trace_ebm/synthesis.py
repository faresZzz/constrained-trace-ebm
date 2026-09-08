"""Rock 5's frozen instance registry: the repair and planning instances C4/C5
and C6 are measured against (PROTOCOL.md §6.3,
docs/rock5-instance-registry-prereg.md).

Registry construction only -- no search engine, no model, no CLI. Everything
here calls into `search.min_hamming_repair` / `search.shortest_goal_plan` as
the exact reference and records what they return; it never approximates or
re-derives the search itself.

**The repair registry** is a nested triple per held-out `(spec_id, tier)`
cell: `d = 1` is the base pair's own negative trace (`d_opt` measured, not
assumed -- prereg §1 shows it is 1 for the whole cohort, but a mismatch is a
finding, not a bug); `d = 2` and `d = 3` are chosen from the full Hamming-1
neighbourhood of the *previous stratum's start trace* (never its repair),
keeping only neighbours whose own measured `d_opt` equals the target and
breaking ties with a hash of `(spec_id, tier, d, position, symbol)` --
deterministic, seedless, blind to every outcome (prereg §2). When no
neighbour attains the target, that stratum -- and every stratum nested inside
it -- is left empty and recorded, never back-filled.

**The planning registry** is one instance per held-out `(spec_id, horizon)`
over the three frozen horizons, using `shortest_goal_plan` as the exact
goal-feasibility oracle (prereg §3).

Both builders return `(instances, report)`; `report` is the R5.0 evidence
prereg §6 requires before R5.2 may start -- histograms, empty/infeasible
tables, and per-stratum root counts, all measured here rather than guessed.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# R5.3/R5.4 additions below (the synth driver and its CLI). Everything above
# this point is the R5.0/R5.1 registry builders -- unchanged.
# ---------------------------------------------------------------------------
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from constrained_trace_ebm import config, dataset, evaluation, train
from constrained_trace_ebm.arms import run_arm
from constrained_trace_ebm.baselines import _dataset_manifest_hash, _hash_payload
from constrained_trace_ebm.dataset import TEST_STRUCTURAL, FrozenCorpus
from constrained_trace_ebm.fsm import EVENTS, Spec, Trace, derive_states
from constrained_trace_ebm.model import BinaryClassifier, EnergyModel
from constrained_trace_ebm.monitors import ProductMonitor, compile_monitor
from constrained_trace_ebm.optim import FEU_BUDGET, _hamming
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.priors import planning_prior
from constrained_trace_ebm.search import min_hamming_repair, shortest_goal_plan
from constrained_trace_ebm.validate import ValidationError

# prereg §3: the three frozen held-out horizons. Not a config knob -- baking a
# fourth in later would silently change what "the" planning registry means.
PLANNING_HORIZONS: tuple[int, ...] = (14, 22, 30)

# PROTOCOL.md §6.3's edit budget B_edit: every repair instance built here has
# d_opt <= 3 by construction (prereg §2, "Feasibility"), so this is the check
# that confirms it rather than a value anything here searches under.
_B_EDIT = 3


@dataclass(frozen=True)
class RepairInstance:
    instance_id: str  # f"{base_pair_hash}:r{d}"
    spec_id: str
    fsm_hash: str
    near_cluster_id: int
    tier: str
    horizon: int
    base_pair_hash: str
    start_events: tuple[str, ...]
    d_opt: int  # 1, 2 or 3 -- measured, never assumed
    optimal_repair: tuple[str, ...]


@dataclass(frozen=True)
class PlanningInstance:
    instance_id: str  # f"{spec_id}:h{horizon}"
    spec_id: str
    fsm_hash: str
    near_cluster_id: int
    horizon: int
    goal_feasible: bool
    len_opt: int | None  # None iff not goal_feasible
    optimal_plan: tuple[str, ...] | None


def _progress(prefix: str, done: int, total: int, *, enabled: bool) -> None:
    if not enabled:
        return
    end = "\n" if done == total else ""
    print(f"\r{prefix}: {done}/{total}", end=end, file=sys.stderr, flush=True)


def _find_stratum(
    spec: Spec,
    monitor: ProductMonitor,
    prev_start: tuple[str, ...],
    target_d: int,
    spec_id: str,
    tier: str,
) -> tuple[tuple[str, ...], tuple[str, ...], int] | None:
    """The chosen `(start, optimal_repair, d_opt)` at stratum `target_d`, or
    `None` if no Hamming-1 neighbour of `prev_start` attains it exactly
    (prereg §2). Enumerates the full `5*len(prev_start)`-member neighbourhood
    -- every `min_hamming_repair` call prices one candidate -- and breaks ties
    with the frozen hash order, never `(position, symbol)` order."""
    best: tuple[str, tuple[str, ...], tuple[str, ...], int] | None = None
    for position, original in enumerate(prev_start):
        for symbol in EVENTS:
            if symbol == original:
                continue
            candidate = prev_start[:position] + (symbol,) + prev_start[position + 1 :]
            found = min_hamming_repair(spec, candidate, monitor)
            if found is None:
                continue
            repaired, d_opt = found
            if d_opt != target_d:
                continue
            digest = hashlib.sha256(
                f"{spec_id}|{tier}|{target_d}|{position}|{symbol}".encode()
            ).hexdigest()
            if best is None or digest < best[0]:
                best = (digest, candidate, repaired, d_opt)
    if best is None:
        return None
    _, candidate, repaired, d_opt = best
    return candidate, repaired, d_opt


def build_repair_registry(
    corpus: FrozenCorpus, *, split: str = TEST_STRUCTURAL, progress: bool = False
) -> tuple[tuple[RepairInstance, ...], dict]:
    """The frozen repair registry: a nested `d_opt in {1, 2, 3}` triple per
    `(spec_id, tier)` cell of `split`, built exactly as
    docs/rock5-instance-registry-prereg.md §2 fixes -- see the module
    docstring for the construction and the empty-stratum rule."""
    cells: dict[tuple[str, str], list] = defaultdict(list)
    for pair in corpus.pairs_for_split(split):
        cells[(pair.spec_id, pair.tier)].append(pair)

    cell_keys = sorted(cells)
    instances: list[RepairInstance] = []
    d_opt_histogram: Counter[int] = Counter()
    empty_strata: Counter[int] = Counter({2: 0, 3: 0})
    empty_stratum_cells: list[tuple[str, str, int]] = []
    d_opt_1_mismatch: list[tuple[str, str, int]] = []
    roots_per_tier: dict[str, set[str]] = defaultdict(set)
    roots_per_stratum: dict[tuple[str, int], set[str]] = defaultdict(set)
    monitor_cache: dict[str, ProductMonitor] = {}

    for done, (spec_id, tier) in enumerate(cell_keys, start=1):
        base = min(cells[(spec_id, tier)], key=lambda pair: pair.pair_hash)
        spec = base.spec
        monitor = monitor_cache.get(spec_id)
        if monitor is None:
            monitor = compile_monitor(spec)
            monitor_cache[spec_id] = monitor
        horizon = int(base.horizon)
        roots_per_tier[tier].add(base.fsm_hash)

        a1 = base.negative
        found1 = min_hamming_repair(spec, a1, monitor)
        if found1 is None:
            raise ValueError(
                f"build_repair_registry: spec {spec_id!r} tier {tier!r} accepts no trace of "
                f"length {len(a1)} at all -- contradicts the corpus non-vacuity guard"
            )
        repaired1, d1 = found1
        if d1 != 1:
            d_opt_1_mismatch.append((spec_id, tier, d1))
        instances.append(
            RepairInstance(
                instance_id=f"{base.pair_hash}:r1",
                spec_id=spec_id,
                fsm_hash=base.fsm_hash,
                near_cluster_id=base.near_cluster_id,
                tier=tier,
                horizon=horizon,
                base_pair_hash=base.pair_hash,
                start_events=a1,
                d_opt=d1,
                optimal_repair=repaired1,
            )
        )
        d_opt_histogram[d1] += 1
        roots_per_stratum[(tier, d1)].add(base.fsm_hash)

        prev_start = a1
        chain_broken = False
        for target_d in (2, 3):
            if chain_broken:
                # No trace exists to search a neighbourhood of: the stratum
                # this one nests inside was already empty (prereg §2).
                empty_strata[target_d] += 1
                empty_stratum_cells.append((spec_id, tier, target_d))
                continue
            found = _find_stratum(spec, monitor, prev_start, target_d, spec_id, tier)
            if found is None:
                empty_strata[target_d] += 1
                empty_stratum_cells.append((spec_id, tier, target_d))
                chain_broken = True
                continue
            start_d, repaired_d, d_opt_d = found
            instances.append(
                RepairInstance(
                    instance_id=f"{base.pair_hash}:r{target_d}",
                    spec_id=spec_id,
                    fsm_hash=base.fsm_hash,
                    near_cluster_id=base.near_cluster_id,
                    tier=tier,
                    horizon=horizon,
                    base_pair_hash=base.pair_hash,
                    start_events=start_d,
                    d_opt=d_opt_d,
                    optimal_repair=repaired_d,
                )
            )
            d_opt_histogram[d_opt_d] += 1
            roots_per_stratum[(tier, d_opt_d)].add(base.fsm_hash)
            prev_start = start_d

        _progress("repair registry", done, len(cell_keys), enabled=progress)

    instance_ids = [instance.instance_id for instance in instances]
    report = {
        "d_opt_histogram": dict(sorted(d_opt_histogram.items())),
        "cells_total": len(cell_keys),
        "empty_strata": dict(sorted(empty_strata.items())),
        "empty_stratum_cells": empty_stratum_cells,
        "roots_per_tier": {
            tier: len(roots) for tier, roots in sorted(roots_per_tier.items())
        },
        # Stringified keys, deliberately: this report is embedded verbatim in
        # `synthesis.run_config.json`, and `json.dumps` rejects a tuple dict
        # key. Found by the smoke run, not by the unit tests -- their fake
        # registry never populated this field.
        "roots_per_stratum": {
            f"{tier}|d{d}": len(roots) for (tier, d), roots in sorted(roots_per_stratum.items())
        },
        "instances_total": len(instances),
        "duplicate_ids": len(instance_ids) - len(set(instance_ids)),
        "budget_infeasible": sum(
            1 for instance in instances if instance.d_opt > _B_EDIT
        ),
        "d_opt_1_mismatch": d_opt_1_mismatch,
    }
    return tuple(instances), report


def build_planning_registry(
    corpus: FrozenCorpus, *, split: str = TEST_STRUCTURAL, progress: bool = False
) -> tuple[tuple[PlanningInstance, ...], dict]:
    """The frozen planning registry: one instance per `(spec_id, horizon)`
    over `split`'s specs and `PLANNING_HORIZONS`, built exactly as
    docs/rock5-instance-registry-prereg.md §3 fixes."""
    pairs = corpus.pairs_for_split(split)
    spec_meta: dict[str, tuple[str, int]] = {}
    for pair in pairs:
        meta = (pair.fsm_hash, pair.near_cluster_id)
        existing = spec_meta.get(pair.spec_id)
        if existing is None:
            spec_meta[pair.spec_id] = meta
        elif existing != meta:
            raise ValueError(
                f"build_planning_registry: spec {pair.spec_id!r} carries inconsistent "
                f"(fsm_hash, near_cluster_id) across pairs: {existing} != {meta}"
            )
    spec_ids = sorted(spec_meta)

    instances: list[PlanningInstance] = []
    len_opt_values: list[int] = []
    infeasible_instances: list[tuple[str, int]] = []
    roots_per_horizon: dict[int, int] = {}
    total = len(spec_ids) * len(PLANNING_HORIZONS)
    done = 0

    for horizon in PLANNING_HORIZONS:
        roots = set()
        for spec_id in spec_ids:
            spec = corpus.specs[spec_id].spec
            fsm_hash, near_cluster_id = spec_meta[spec_id]
            roots.add(fsm_hash)
            if spec.goal is None:
                raise ValueError(
                    f"build_planning_registry: spec {spec_id!r} in split {split!r} has no goal "
                    "-- prereg §3 assumes 180/180 held-out specs carry a Reach goal"
                )
            found = shortest_goal_plan(spec, horizon)
            feasible = found is not None
            plan, length = found if found is not None else (None, None)
            if feasible:
                len_opt_values.append(length)
            else:
                infeasible_instances.append((spec_id, horizon))
            instances.append(
                PlanningInstance(
                    instance_id=f"{spec_id}:h{horizon}",
                    spec_id=spec_id,
                    fsm_hash=fsm_hash,
                    near_cluster_id=near_cluster_id,
                    horizon=horizon,
                    goal_feasible=feasible,
                    len_opt=length,
                    optimal_plan=plan,
                )
            )
            done += 1
            _progress("planning registry", done, total, enabled=progress)
        roots_per_horizon[horizon] = len(roots)

    instance_ids = [instance.instance_id for instance in instances]
    report = {
        "len_opt_histogram": dict(sorted(Counter(len_opt_values).items())),
        "len_opt_min": min(len_opt_values) if len_opt_values else None,
        "len_opt_median": statistics.median(len_opt_values) if len_opt_values else None,
        "len_opt_max": max(len_opt_values) if len_opt_values else None,
        "goal_feasible": len(len_opt_values),
        "goal_infeasible": len(infeasible_instances),
        "infeasible_instances": infeasible_instances,
        "roots_per_horizon": dict(sorted(roots_per_horizon.items())),
        "instances_total": len(instances),
        "duplicate_ids": len(instance_ids) - len(set(instance_ids)),
    }
    return tuple(instances), report


# ---------------------------------------------------------------------------
# R5.3/R5.4: the synth driver. `arms.run_arm` (PROTOCOL.md §6.1, §6.2) is the
# ONLY search engine used below -- nothing here reimplements a prior, a
# projection or an optimiser. What this section adds is everything R5.3
# names "certify": re-derive states with the project's single
# `fsm.derive_states` path (never a cached state), call `oracle.check`, and
# only then decide success -- "the verdict never comes from the search."
#
# **Which `spec` `run_arm` sees for `task="planning"`.** PROTOCOL.md §6.2
# never says, and `arms.py`/`priors.py` are agnostic (neither module
# mentions `spec.goal` at all -- grep confirms it). This driver passes the
# BARE spec (goal excluded from `spec.properties`) to `run_arm`, and reaches
# for `spec.planning_spec()` only at certification time, matching the R5.2
# timing pilot's own convention (`scratchpad/pilot_r52.py`:
# `arms.run_arm(task="planning", ..., spec=spec, ...)` then
# `check(spec.planning_spec(), Trace(events=r.events))`). The alternative --
# feeding `planning_spec()` into the search so the objective itself sees the
# goal -- is defensible too (`l2_exact`'s cost would then measure
# probability of satisfying goal+constraints jointly, not just constraints);
# it was not chosen, for consistency with that precedent. Flagged for the
# supervisor to override if the intended reading is the other one.
# ---------------------------------------------------------------------------

# PROTOCOL.md §6.1/§6.2: the three frozen searches, three independent
# search seeds per instance x arm.
SEARCHES: tuple[str, ...] = ("random", "cem", "gradient")
SEARCH_SEEDS: tuple[int, ...] = (0, 1, 2)

# docs/rock5-registry-sizing.md §1.1: the two learned-objective checkpoint
# arms this registry loads. `l2_exact` has no checkpoint at all (below).
SYNTHESIS_ARMS: tuple[str, ...] = ("global", "binary_classifier")

DEFAULT_RESULTS_DIR = evaluation.DEFAULT_RESULTS_DIR
DEFAULT_CHECKPOINT_DIR = train.DEFAULT_CHECKPOINT_DIR
DEFAULT_SHARD_DIR_NAME = "synthesis_shards"

# PROTOCOL.md §7's frozen key plus the minimal fields it names, in the exact
# order the R5.4 spec fixes. Non-applicable fields are the empty string,
# never `0` (docs/rock5-registry-sizing.md §3's `claims._load_rows` guard
# only rejects an empty KEY field, so this is safe for every other column).
SYNTHESIS_COLUMNS: tuple[str, ...] = (
    "task", "instance_id", "objective", "search", "checkpoint_seed", "search_seed",
    "fsm_hash", "near_cluster_id", "spec_id", "tier", "horizon", "d_opt_stratum", "start_prior_hash",
    "edit_radius", "budget_feu", "feu_spent", "forwards", "backwards", "candidates",
    "population", "elites", "iterations", "restarts", "stop_rule",
    "selected_score", "snapped_trace_hash", "derived_states_hash", "l1_valid", "success",
    "d_found", "d_opt", "edit_ratio",
    "goal_reached", "constraint_violated", "len_found", "len_opt", "plan_length_ratio",
    "wall_seconds", "oracle_calls",
    "model_hash", "config_hash", "dataset_manifest_hash", "run_config_hash",
)

_SYNTHESIS_KEY_FIELDS: tuple[str, ...] = (
    "task", "instance_id", "objective", "search", "checkpoint_seed", "search_seed",
)

# Populated on every row, both tasks -- safe for a blanket `math.isfinite` scan.
_ALWAYS_NUMERIC_FIELDS: tuple[str, ...] = (
    "horizon", "budget_feu", "feu_spent", "forwards", "backwards", "candidates",
    "restarts", "wall_seconds", "oracle_calls",
)
# `selected_score` is NOT in the blanket scan above: `l2_exact`'s hard cost is
# exactly `0.0` or `+inf` by design (arms.py's own module docstring -- "the
# ~99% of random draws that score +inf are the ordinary, expected outcome of
# searching a radius-3 ball"), so a row can legitimately carry `selected_score
# == inf` when the arm never found a single valid candidate. NaN is never
# legitimate for any objective, and neither is `+inf` for a model objective
# (`l3_margin`/`classifier_logit`), whose forward pass should never blow up.
# "" on the other task's rows (or on a non-CEM search, for population/elites/
# iterations) -- `math.isfinite("")` raises, so these get their own scan.
_OPTIONAL_NUMERIC_FIELDS: tuple[str, ...] = (
    "population", "elites", "iterations", "d_opt_stratum", "edit_radius",
    "d_found", "d_opt", "edit_ratio", "len_found", "len_opt", "plan_length_ratio",
)


@dataclass(frozen=True)
class _ModelSlot:
    """One `(objective, checkpoint_seed)` cell's model, built once and reused
    across every instance x search x search_seed -- rebuilding per row would
    multiply the ~23h production run's cost for nothing. `model` is `None`
    iff `objective == "l2_exact"` (structural, no checkpoint --
    docs/rock5-registry-sizing.md §3): `checkpoint_seed` is then the literal
    string `"none"`, never `0` (would collide with checkpoint 0) and never
    `""` (`claims._load_rows` rejects an empty key field)."""

    objective: str
    checkpoint_seed: str
    model: EnergyModel | BinaryClassifier | None
    model_hash: str
    config_hash: str


def _build_model_slots(checkpoints: Sequence) -> tuple[_ModelSlot, ...]:
    """The 7 slots of docs/rock5-registry-sizing.md §1.1: 3 `l3_margin`
    (checkpoint arm `global`) + 3 `classifier_logit` (checkpoint arm
    `binary_classifier`) + 1 `l2_exact` (no checkpoint, `config_hash` from
    the frozen project config since it has none of its own to report).
    `checkpoints` is scored as given -- mirrors `baselines._run_baselines`'s
    own reuse convention -- so a test can pass a smaller/fake set directly."""
    arm_to_objective = {"global": "l3_margin", "binary_classifier": "classifier_logit"}
    slots: list[_ModelSlot] = []
    for ckpt in checkpoints:
        objective = arm_to_objective.get(ckpt.arm)
        if objective is None:
            continue
        slots.append(
            _ModelSlot(
                objective=objective,
                checkpoint_seed=str(ckpt.model_seed),
                model=ckpt.build_model(),
                model_hash=ckpt.sha256,
                config_hash=ckpt.config_hash,
            )
        )
    slots.append(
        _ModelSlot(
            objective="l2_exact",
            checkpoint_seed="none",
            model=None,
            model_hash="",
            config_hash=config.FrozenConfig().config_hash(),
        )
    )
    return tuple(slots)


def _run_seed(task: str, instance_id: str, objective: str, search: str, checkpoint_seed: str, search_seed: int) -> int:
    """The per-run seed `run_arm` receives: a 60-bit slice of
    `sha256(task|instance_id|objective|search|checkpoint_seed|search_seed)`,
    never a table kept in sync by hand. Deterministic and reproducible from
    the registry alone (re-running the same cell -- e.g. a resumed shard --
    reproduces it bit-for-bit), and 60 bits stays comfortably inside every
    RNG this project seeds with it (`random.Random`,
    `np.random.default_rng`, `torch.Generator.manual_seed`)."""
    key = f"{task}|{instance_id}|{objective}|{search}|{checkpoint_seed}|{search_seed}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    return int(digest[:15], 16)


def _trace_hash(events: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(events)).encode()).hexdigest()


def _states_hash(states: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(states)).encode()).hexdigest()


def _goal_arrival_index(spec: Spec, states: Sequence[int]) -> int | None:
    """The first index within `min(spec.goal.k, len(states) - 1)` at which
    `spec.goal.props` hold -- `search.shortest_goal_plan`'s own deadline
    convention, checked independently by `tests/test_search.py`'s
    `_brute_min_goal_plan`. `None` if the goal is never reached inside the
    deadline (including a trace that fell into `SINK`: `fsm.labels.get`
    returns `frozenset()` there, same as every other unlabelled state)."""
    assert spec.goal is not None
    deadline = min(spec.goal.k, len(states) - 1)
    for i in range(deadline + 1):
        if spec.goal.props <= spec.fsm.labels.get(states[i], frozenset()):
            return i
    return None


def _or_empty(value: int | None) -> int | str:
    return "" if value is None else value


def _repair_row(
    instance: RepairInstance,
    spec: Spec,
    slot: _ModelSlot,
    search: str,
    search_seed: int,
    dataset_manifest_hash: str,
) -> dict:
    """One `task="repair"` cell. `snapped_events` is carried for the shard
    only (test re-certification); `SYNTHESIS_COLUMNS` never names it, so
    `_atomic_write_csv`'s column-indexed write silently drops it."""
    seed = _run_seed("repair", instance.instance_id, slot.objective, search, slot.checkpoint_seed, search_seed)
    result = run_arm(
        task="repair", objective=slot.objective, search=search, spec=spec,
        horizon=instance.horizon, start=instance.start_events, model=slot.model, seed=seed,
    )
    states = derive_states(spec.fsm, result.events)  # R2: the one derive_states path, never a cache
    l1_valid = check(spec, Trace(events=result.events)).valid
    d_found = _hamming(result.events, instance.start_events)
    success = l1_valid and d_found <= _B_EDIT
    return {
        "task": "repair",
        "instance_id": instance.instance_id,
        "objective": slot.objective,
        "search": search,
        "checkpoint_seed": slot.checkpoint_seed,
        "search_seed": search_seed,
        "fsm_hash": instance.fsm_hash,
        "near_cluster_id": instance.near_cluster_id,
        "spec_id": instance.spec_id,
        "tier": instance.tier,
        "horizon": instance.horizon,
        "d_opt_stratum": instance.d_opt,
        "start_prior_hash": _trace_hash(instance.start_events),
        "edit_radius": _B_EDIT,
        "budget_feu": FEU_BUDGET,
        "feu_spent": result.feu_spent,
        "forwards": result.forwards,
        "backwards": result.backwards,
        "candidates": result.candidates,
        "population": _or_empty(result.population),
        "elites": _or_empty(result.elites),
        "iterations": _or_empty(result.iterations),
        "restarts": result.restarts,
        "stop_rule": result.stop_rule,
        "selected_score": result.objective,
        "snapped_trace_hash": _trace_hash(result.events),
        "derived_states_hash": _states_hash(states),
        "l1_valid": l1_valid,
        "success": success,
        "d_found": d_found,
        "d_opt": instance.d_opt,
        "edit_ratio": (d_found / instance.d_opt) if success else "",
        "goal_reached": "",
        "constraint_violated": "",
        "len_found": "",
        "len_opt": "",
        "plan_length_ratio": "",
        "wall_seconds": result.wall_seconds,
        "oracle_calls": 1,
        "model_hash": slot.model_hash,
        "config_hash": slot.config_hash,
        "dataset_manifest_hash": dataset_manifest_hash,
        "run_config_hash": "",
        "snapped_events": list(result.events),
    }


def _planning_row(
    instance: PlanningInstance,
    spec: Spec,
    slot: _ModelSlot,
    search: str,
    search_seed: int,
    dataset_manifest_hash: str,
) -> dict:
    """One `task="planning"` cell. Two oracle calls, both outside the FEU
    budget (PROTOCOL.md §6.1 already audits oracle calls separately from
    search cost): one against `spec.planning_spec()` for the composite
    goal+constraints verdict (`l1_valid`/`success` -- matches
    `scratchpad/pilot_r52.py`'s own convention), one against the bare `spec`
    for the safety-only breakdown `constraint_violated` needs independently
    of whether the goal was reached."""
    seed = _run_seed("planning", instance.instance_id, slot.objective, search, slot.checkpoint_seed, search_seed)
    result = run_arm(
        task="planning", objective=slot.objective, search=search, spec=spec,
        horizon=instance.horizon, start=None, model=slot.model, seed=seed,
    )
    states = derive_states(spec.fsm, result.events)
    l1_valid = check(spec.planning_spec(), Trace(events=result.events)).valid
    constraint_violated = not check(spec, Trace(events=result.events)).valid
    arrival = _goal_arrival_index(spec, states)
    goal_reached = arrival is not None
    success = l1_valid
    len_found = arrival if arrival is not None else ""
    plan_length_ratio = (arrival / instance.len_opt) if success else ""
    prior = planning_prior(spec.fsm, instance.horizon)
    start_prior_hash = hashlib.sha256(prior.marginals.numpy().tobytes()).hexdigest()
    return {
        "task": "planning",
        "instance_id": instance.instance_id,
        "objective": slot.objective,
        "search": search,
        "checkpoint_seed": slot.checkpoint_seed,
        "search_seed": search_seed,
        "fsm_hash": instance.fsm_hash,
        "near_cluster_id": instance.near_cluster_id,
        "spec_id": instance.spec_id,
        "tier": "",
        "horizon": instance.horizon,
        "d_opt_stratum": "",
        "start_prior_hash": start_prior_hash,
        "edit_radius": "",
        "budget_feu": FEU_BUDGET,
        "feu_spent": result.feu_spent,
        "forwards": result.forwards,
        "backwards": result.backwards,
        "candidates": result.candidates,
        "population": _or_empty(result.population),
        "elites": _or_empty(result.elites),
        "iterations": _or_empty(result.iterations),
        "restarts": result.restarts,
        "stop_rule": result.stop_rule,
        "selected_score": result.objective,
        "snapped_trace_hash": _trace_hash(result.events),
        "derived_states_hash": _states_hash(states),
        "l1_valid": l1_valid,
        "success": success,
        "d_found": "",
        "d_opt": "",
        "edit_ratio": "",
        "goal_reached": goal_reached,
        "constraint_violated": constraint_violated,
        "len_found": len_found,
        "len_opt": instance.len_opt,
        "plan_length_ratio": plan_length_ratio,
        "wall_seconds": result.wall_seconds,
        "oracle_calls": 2,
        "model_hash": slot.model_hash,
        "config_hash": slot.config_hash,
        "dataset_manifest_hash": dataset_manifest_hash,
        "run_config_hash": "",
        "snapped_events": list(result.events),
    }


def _expected_synthesis_keys(
    repair_instances: Sequence[RepairInstance],
    planning_instances: Sequence[PlanningInstance],
    slots: Sequence[_ModelSlot],
    *,
    searches: tuple[str, ...] = SEARCHES,
    search_seeds: tuple[int, ...] = SEARCH_SEEDS,
) -> set[tuple]:
    """Built BEFORE any search runs (mirrors `baselines._expected_baseline_keys`):
    `_run_synthesis_core`'s anti-join fails loudly on any missing, duplicate
    or extra key rather than trusting a row count alone. Skips
    goal-infeasible planning instances -- PROTOCOL.md §6.3 restricts C6's
    headline (and therefore this registry's planning rows) to goal-feasible
    instances; repair instances are budget-feasible by construction
    (`build_repair_registry`'s own docstring)."""
    keys: set[tuple] = set()
    for instance in repair_instances:
        for slot in slots:
            for search in searches:
                for search_seed in search_seeds:
                    keys.add(
                        ("repair", instance.instance_id, slot.objective, search, slot.checkpoint_seed, search_seed)
                    )
    for instance in planning_instances:
        if not instance.goal_feasible:
            continue
        for slot in slots:
            for search in searches:
                for search_seed in search_seeds:
                    keys.add(
                        ("planning", instance.instance_id, slot.objective, search, slot.checkpoint_seed, search_seed)
                    )
    return keys


def _assert_checkpoint_seed_biconditional(rows: Sequence[dict]) -> None:
    """docs/rock5-registry-sizing.md §3: `checkpoint_seed == "none"` iff
    `objective == "l2_exact"`, over every emitted row."""
    bad = [r for r in rows if (r["checkpoint_seed"] == "none") != (r["objective"] == "l2_exact")]
    if bad:
        raise ValidationError(
            f"checkpoint_seed/objective biconditional violated on {len(bad)} row(s), e.g. "
            f"{[(r['instance_id'], r['objective'], r['checkpoint_seed']) for r in bad[:5]]}"
        )


def _assert_model_hash_biconditional(rows: Sequence[dict]) -> None:
    """`model_hash == ""` iff `objective == "l2_exact"` (sizing doc §3, the
    Rock 4 `position_only` precedent: all its rows have `model_hash == ""`)."""
    bad = [r for r in rows if (r["model_hash"] == "") != (r["objective"] == "l2_exact")]
    if bad:
        raise ValidationError(
            f"model_hash/objective biconditional violated on {len(bad)} row(s), e.g. "
            f"{[(r['instance_id'], r['objective'], r['model_hash']) for r in bad[:5]]}"
        )


def _assert_optional_numeric_finite(rows: Sequence[dict]) -> None:
    """`evaluation._assert_no_nan_inf` assumes every listed field is always a
    number; the task-specific columns are `""` on the other task's rows (and
    population/elites/iterations are `""` off-CEM), so they get their own
    scan that skips the empty-string case instead of raising on it."""
    for row in rows:
        for field in _OPTIONAL_NUMERIC_FIELDS:
            value = row[field]
            if value != "" and not math.isfinite(value):
                raise ValidationError(f"non-finite value {value!r} in optional column {field!r} of row {row}")


def _assert_selected_score_sane(rows: Sequence[dict]) -> None:
    """`selected_score` is excluded from `_ALWAYS_NUMERIC_FIELDS` (see that
    constant's comment): `l2_exact` legitimately scores `+inf` when an arm
    never finds a single valid candidate in its budget. NaN is never
    legitimate for any objective, and `+inf` is never legitimate for a model
    objective (`l3_margin`/`classifier_logit`) -- a forward pass blowing up
    is a real defect, not an expected outcome."""
    for row in rows:
        score = row["selected_score"]
        if math.isnan(score):
            raise ValidationError(f"NaN selected_score in row {row}")
        if row["objective"] != "l2_exact" and not math.isfinite(score):
            raise ValidationError(f"non-finite selected_score {score!r} for a model objective in row {row}")


def _atomic_write_csv(path: Path, rows: Sequence[dict], columns: tuple[str, ...]) -> None:
    """`evaluation._write_csv` opens its target with plain `open(path, "w")`
    -- not atomic, so an interrupted ~23h run could leave a truncated,
    plausible-looking `synthesis.csv` on disk. Writes to a temp file in the
    same directory and `os.replace`s it into place, so a reader only ever
    sees the previous complete file or the new complete file, never a
    partial one. Column-indexed like `evaluation._write_csv`, so an extra
    dict key (e.g. a shard row's `snapped_events`) is silently dropped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({col: evaluation._format_value(row[col]) for col in columns})
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Same atomicity as `_atomic_write_csv`, for `run_config.json` and for
    the per-instance shards below (a shard half-written by a killed process
    must never be mistaken for a complete, resumable one)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _shard_path(shard_dir: Path, task: str, instance_id: str) -> Path:
    return Path(shard_dir) / task / f"{instance_id}.json"


def _load_shard(path: Path) -> list[dict] | None:
    """`None` if no usable shard exists -- absent, unreadable or malformed --
    so the caller always falls back to recomputing rather than trusting a
    half-written file. Shards are scratch, never the registry: a corrupt one
    simply is not resumed from."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    rows = payload.get("rows")
    if not isinstance(rows, list):
        return None
    return rows


def _write_shard(path: Path, task: str, instance_id: str, rows: list[dict]) -> None:
    _atomic_write_json(path, {"task": task, "instance_id": instance_id, "rows": rows})


def _run_all_cells(
    spec_lookup: dict[str, Spec],
    repair_instances: Sequence[RepairInstance],
    planning_instances: Sequence[PlanningInstance],
    slots: Sequence[_ModelSlot],
    *,
    shard_dir: Path,
    dataset_manifest_hash: str,
    resume: bool = True,
    searches: tuple[str, ...] = SEARCHES,
    search_seeds: tuple[int, ...] = SEARCH_SEEDS,
    progress: bool = False,
) -> tuple[list[dict], dict]:
    """Runs every `(objective, checkpoint_seed) x search x search_seed` cell
    over every instance via `arms.run_arm`, one JSON shard per instance under
    `<shard_dir>/<task>/<instance_id>.json` -- the production run is ~23h, so
    an instance whose shard already exists and parses is never recomputed
    (`resume=True`, the CLI's default). Takes `spec_lookup` rather than a
    `FrozenCorpus` so a test can hand it a two-entry dict instead of a real
    corpus. Returns the flattened rows and a stats dict
    (`instances_recomputed`/`instances_skipped_resume`/
    `planning_infeasible_skipped`) both the CLI and the resume test read."""
    shard_dir = Path(shard_dir)
    rows: list[dict] = []
    instances_recomputed = 0
    instances_skipped_resume = 0
    planning_infeasible_skipped = 0

    total = len(repair_instances) + len(planning_instances)
    done = 0
    for instance in repair_instances:
        path = _shard_path(shard_dir, "repair", instance.instance_id)
        cached = _load_shard(path) if resume else None
        if cached is not None:
            rows.extend(cached)
            instances_skipped_resume += 1
        else:
            spec = spec_lookup[instance.spec_id]
            instance_rows = [
                _repair_row(instance, spec, slot, search, search_seed, dataset_manifest_hash)
                for slot in slots
                for search in searches
                for search_seed in search_seeds
            ]
            _write_shard(path, "repair", instance.instance_id, instance_rows)
            rows.extend(instance_rows)
            instances_recomputed += 1
        done += 1
        _progress("synth", done, total, enabled=progress)

    for instance in planning_instances:
        if not instance.goal_feasible:
            planning_infeasible_skipped += 1
            done += 1
            continue
        path = _shard_path(shard_dir, "planning", instance.instance_id)
        cached = _load_shard(path) if resume else None
        if cached is not None:
            rows.extend(cached)
            instances_skipped_resume += 1
        else:
            spec = spec_lookup[instance.spec_id]
            instance_rows = [
                _planning_row(instance, spec, slot, search, search_seed, dataset_manifest_hash)
                for slot in slots
                for search in searches
                for search_seed in search_seeds
            ]
            _write_shard(path, "planning", instance.instance_id, instance_rows)
            rows.extend(instance_rows)
            instances_recomputed += 1
        done += 1
        _progress("synth", done, total, enabled=progress)

    stats = {
        "instances_recomputed": instances_recomputed,
        "instances_skipped_resume": instances_skipped_resume,
        "planning_infeasible_skipped": planning_infeasible_skipped,
    }
    return rows, stats


def _run_synthesis_core(
    spec_lookup: dict[str, Spec],
    repair_instances: Sequence[RepairInstance],
    planning_instances: Sequence[PlanningInstance],
    slots: Sequence[_ModelSlot],
    *,
    shard_dir: Path,
    out_csv: Path,
    out_run_config: Path,
    dataset_manifest_hash: str,
    base_run_config: dict,
    resume: bool = True,
    limit: int | None = None,
    searches: tuple[str, ...] = SEARCHES,
    search_seeds: tuple[int, ...] = SEARCH_SEEDS,
    progress: bool = False,
) -> dict:
    """Runs `_run_all_cells`, audits, and atomically writes `out_csv` +
    `out_run_config` -- split out of `run_synthesis` (below) so a test can
    drive it with a hand-built `spec_lookup`/registries/`slots` and never
    touch a real corpus or checkpoint (mirrors `baselines._run_baselines` /
    `run_baselines`'s own split). `limit` truncates BOTH registries to their
    first `limit` instances (deterministic -- `build_*_registry`'s own
    order), sets `run_config["partial"] = True`, and skips the completeness
    anti-join with a loud warning: for smoke tests only, never the gate. A
    failing audit raises before `out_csv`/`out_run_config` are touched."""
    repair_instances = tuple(repair_instances)
    planning_instances = tuple(planning_instances)
    if limit is not None:
        repair_instances = repair_instances[:limit]
        planning_instances = planning_instances[:limit]
    partial = limit is not None

    rows, run_stats = _run_all_cells(
        spec_lookup, repair_instances, planning_instances, slots,
        shard_dir=shard_dir, dataset_manifest_hash=dataset_manifest_hash, resume=resume,
        searches=searches, search_seeds=search_seeds, progress=progress,
    )

    expected = _expected_synthesis_keys(
        repair_instances, planning_instances, slots, searches=searches, search_seeds=search_seeds
    )
    if partial:
        print(
            f"ctebm synth: --limit={limit} set -- completeness audit SKIPPED (this run is PARTIAL): "
            f"{len(rows)} row(s) written, {len(expected)} would be expected at full completeness",
            file=sys.stderr,
        )
    else:
        evaluation._assert_expected_vs_observed(expected, rows, _SYNTHESIS_KEY_FIELDS)

    _assert_checkpoint_seed_biconditional(rows)
    _assert_model_hash_biconditional(rows)
    evaluation._assert_no_nan_inf(rows, _ALWAYS_NUMERIC_FIELDS)
    _assert_optional_numeric_finite(rows)
    _assert_selected_score_sane(rows)

    rows.sort(
        key=lambda r: (r["task"], r["instance_id"], r["objective"], r["search"], r["checkpoint_seed"], r["search_seed"])
    )

    run_config = dict(base_run_config)
    run_config["dataset_manifest_hash"] = dataset_manifest_hash
    run_config["partial"] = partial
    run_config["limit"] = limit
    run_config["expected_rows"] = len(expected)
    run_config["observed_rows"] = len(rows)
    run_config["repair_instances"] = len(repair_instances)
    run_config["planning_instances"] = len(planning_instances)
    run_config["resume_stats"] = run_stats
    # docs/rock5-instance-registry-prereg.md §8: the amended per-root-per-
    # stratum subsample rule is a FALLBACK the production run may take, and
    # only on measured wall-clock time -- never applied silently by this
    # driver, so it is recorded as not-taken here rather than implemented.
    run_config["subsample_taken"] = False
    run_config["subsample_rule"] = None
    run_config_hash = _hash_payload(run_config)
    run_config["run_config_hash"] = run_config_hash
    for row in rows:
        row["run_config_hash"] = run_config_hash

    _atomic_write_csv(out_csv, rows, SYNTHESIS_COLUMNS)
    _atomic_write_json(out_run_config, run_config)

    return {
        "rows": len(rows),
        "expected_rows": len(expected),
        "partial": partial,
        "repair_instances": len(repair_instances),
        "planning_instances": len(planning_instances),
        **run_stats,
    }


def run_synthesis(
    corpus: FrozenCorpus | None = None,
    *,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    shard_dir: Path | None = None,
    resume: bool = True,
    limit: int | None = None,
    task: str = "both",
    frozen: config.FrozenConfig | None = None,
    progress: bool = False,
) -> dict:
    """`ctebm synth`'s entry point: loads the real HEAD checkpoints
    (`global`, `binary_classifier`) and the frozen corpus, runs every guard
    `evaluation.py` already has for them, builds the repair and/or planning
    registries, runs every cell through `arms.run_arm`, certifies with
    `fsm.derive_states` + `oracle.check`, and writes `results/synthesis.csv`
    + `results/synthesis.run_config.json`. A failing guard or a failing
    completeness audit raises before either file is written."""
    if task not in ("repair", "planning", "both"):
        raise ValidationError(f"run_synthesis: task must be 'repair', 'planning' or 'both', got {task!r}")

    torch.set_num_threads(config.TORCH_THREADS)
    checkpoint_dir = Path(checkpoint_dir)
    results_dir = Path(results_dir)
    shard_dir = Path(shard_dir) if shard_dir is not None else results_dir / DEFAULT_SHARD_DIR_NAME
    corpus = corpus if corpus is not None else dataset.load_corpus()

    checkpoints = evaluation._load_checkpoints(
        checkpoint_dir, results_dir / "training_runs.json", arms=SYNTHESIS_ARMS
    )
    evaluation._guard_stale_checkpoints(checkpoints, frozen.config_hash() if frozen is not None else None)
    evaluation._guard_artifact_hashes(checkpoints, corpus)
    evaluation._guard_commit_consistency(checkpoints)
    eval_fsm_hashes = {r.fsm_hash for r in corpus.roots_for_tuning_split(dataset.TEST_STRUCTURAL)}
    eval_near_cluster_ids = evaluation._near_cluster_ids_of(corpus, eval_fsm_hashes)
    evaluation._guard_split_mismatch(checkpoints, eval_fsm_hashes)
    evaluation._guard_proximity_leak(corpus, checkpoints, eval_near_cluster_ids)

    slots = _build_model_slots(checkpoints)

    repair_instances: tuple[RepairInstance, ...] = ()
    planning_instances: tuple[PlanningInstance, ...] = ()
    registry_report: dict = {}
    if task in ("repair", "both"):
        repair_instances, repair_report = build_repair_registry(corpus, progress=progress)
        registry_report["repair"] = repair_report
    if task in ("planning", "both"):
        planning_instances, planning_report = build_planning_registry(corpus, progress=progress)
        registry_report["planning"] = planning_report

    dataset_manifest_hash = _dataset_manifest_hash(corpus)
    spec_lookup = {spec_id: record.spec for spec_id, record in corpus.specs.items()}

    base_run_config = evaluation._base_run_config(
        corpus, checkpoints, eval_fsm_hashes, eval_near_cluster_ids,
        declared_arms=list(SYNTHESIS_ARMS), regime_filter="not_applicable_to_synthesis",
        expected_rows=0, observed_rows=0,  # both overwritten by _run_synthesis_core
    )
    base_run_config["registry"] = registry_report
    base_run_config["task_filter"] = task

    return _run_synthesis_core(
        spec_lookup, repair_instances, planning_instances, slots,
        shard_dir=shard_dir,
        out_csv=results_dir / "synthesis.csv",
        out_run_config=results_dir / "synthesis.run_config.json",
        dataset_manifest_hash=dataset_manifest_hash,
        base_run_config=base_run_config,
        resume=resume, limit=limit, progress=progress,
    )

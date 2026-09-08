"""Tests for `constrained_trace_ebm.synthesis`'s R5.3/R5.4 synth driver: the
`task x objective x search x checkpoint_seed x search_seed` matrix run
through `arms.run_arm`, certified with `fsm.derive_states` + `oracle.check`
(never the search's own verdict), written atomically to a CSV + run_config
with resumable per-instance JSON shards (PROTOCOL.md §6.3, §7;
docs/rock5-registry-sizing.md).

Everything below drives the mid-level `_run_synthesis_core`/`_run_all_cells`
directly, with a hand-built TINY registry (2 repair + 2 planning instances,
one of the latter deliberately goal-infeasible) and TINY untrained models
(`config.Architecture` at `d_model=8`, `tests/test_arms.py`'s own
`TINY_ARCH`) -- never `run_synthesis` itself, which needs a real corpus and
real checkpoints and is exercised separately by the smoke invocation in the
implementation report (mirrors how `tests/test_baselines.py` drives
`_run_baselines`, not `run_baselines`, for the same reason).

**Why one repair instance is built to NEVER succeed.** `_impossible_repair_spec`
labels its only state "error" from index 0, so `Never({"error"})` is violated
by every trace, at every horizon, under every search -- a deterministic,
guaranteed-failure fixture for the "non-applicable field is the empty
string, not 0" checks, which otherwise would need many search-seed retries
to find a failure by chance.
"""

from __future__ import annotations

import csv
import inspect
import json

import pytest
import torch

from constrained_trace_ebm.config import Architecture
from constrained_trace_ebm.fsm import EVENTS, FSM, Spec, Trace, derive_states
from constrained_trace_ebm.model import BinaryClassifier, EnergyModel
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, Reach
from constrained_trace_ebm.synthesis import (
    SYNTHESIS_COLUMNS,
    PlanningInstance,
    RepairInstance,
    _atomic_write_csv,
    _atomic_write_json,
    _expected_synthesis_keys,
    _ModelSlot,
    _run_all_cells,
    _run_synthesis_core,
    _shard_path,
    _states_hash,
    _trace_hash,
)
from constrained_trace_ebm.validate import ValidationError

TINY_ARCH = Architecture(layers=1, d_model=8, heads=1, d_ff=8, dropout=0.0)

# ---------------------------------------------------------------------------
# Fixtures: two repair specs, two planning specs, hand-built instances.
# ---------------------------------------------------------------------------


def _spec(n_states, transitions, labels, properties, goal=None) -> Spec:
    return Spec(
        fsm=FSM(n_states=n_states, transitions=transitions, initial=0, labels=labels),
        properties=properties,
        goal=goal,
    )


def _impossible_repair_spec() -> Spec:
    """Every event self-loops at state 0, labelled "error" from index 0 --
    `Never({"error"})` is violated by every trace of every length. No arm,
    objective or search can ever repair it."""
    return _spec(1, {(0, e): 0 for e in EVENTS}, {0: frozenset({"error"})}, (Never(frozenset({"error"})),))


def _repairable_spec() -> Spec:
    """State 0 is safe ("idle"); `req0` is the only event leaving it, into an
    absorbing "error" state. A trace with exactly one `req0` has `d_opt=1`:
    editing that one position to any other symbol restores validity."""
    transitions = {(1, e): 1 for e in EVENTS}
    transitions[(0, "req0")] = 1
    for e in EVENTS:
        if e != "req0":
            transitions[(0, e)] = 0
    return _spec(2, transitions, {0: frozenset({"idle"}), 1: frozenset({"error"})}, (Never(frozenset({"error"})),))


def _feasible_planning_spec() -> Spec:
    """State 0 -> req0 -> state 1 ("full"), absorbing; every other event
    self-loops at 0. No safety property, so `constraint_violated` is always
    False here and success reduces to `goal_reached` alone."""
    transitions = {(1, e): 1 for e in EVENTS}
    transitions[(0, "req0")] = 1
    for e in EVENTS:
        if e != "req0":
            transitions[(0, e)] = 0
    return _spec(2, transitions, {0: frozenset(), 1: frozenset({"full"})}, (), goal=Reach(frozenset({"full"}), 1))


def _infeasible_planning_spec() -> Spec:
    """A single, permissive state never labelled "full" -- the goal can never
    be reached at any horizon."""
    return _spec(1, {(0, e): 0 for e in EVENTS}, {0: frozenset()}, (), goal=Reach(frozenset({"full"}), 1))


_SPEC_LOOKUP: dict[str, Spec] = {
    "impossible": _impossible_repair_spec(),
    "repairable": _repairable_spec(),
    "feasible": _feasible_planning_spec(),
    "infeasible": _infeasible_planning_spec(),
}

_REPAIR_INSTANCES: tuple[RepairInstance, ...] = (
    RepairInstance(
        instance_id="fail:r1", spec_id="impossible", fsm_hash="fsm-a", near_cluster_id=0,
        tier="t1", horizon=4, base_pair_hash="fail",
        start_events=("tick", "tick", "tick", "tick"), d_opt=1,
        optimal_repair=("tick", "tick", "tick", "tick"),
    ),
    RepairInstance(
        instance_id="ok:r1", spec_id="repairable", fsm_hash="fsm-b", near_cluster_id=0,
        tier="t1", horizon=4, base_pair_hash="ok",
        start_events=("req0", "tick", "tick", "tick"), d_opt=1,
        optimal_repair=("tick", "tick", "tick", "tick"),
    ),
)
_REPAIR_BY_ID = {i.instance_id: i for i in _REPAIR_INSTANCES}

_PLANNING_INSTANCES: tuple[PlanningInstance, ...] = (
    PlanningInstance(
        instance_id="feasible:h4", spec_id="feasible", fsm_hash="fsm-c", near_cluster_id=0,
        horizon=4, goal_feasible=True, len_opt=1, optimal_plan=("req0", "tick", "tick", "tick"),
    ),
    PlanningInstance(
        instance_id="infeasible:h4", spec_id="infeasible", fsm_hash="fsm-d", near_cluster_id=0,
        horizon=4, goal_feasible=False, len_opt=None, optimal_plan=None,
    ),
)
_PLANNING_BY_ID = {i.instance_id: i for i in _PLANNING_INSTANCES}

# One goal-feasible planning instance is excluded from row generation
# (goal-infeasible); this is the count of instances that DO get 63 rows each.
_N_ROW_INSTANCES = len(_REPAIR_INSTANCES) + 1


@pytest.fixture(scope="module")
def slots() -> tuple[_ModelSlot, ...]:
    """7 slots (docs/rock5-registry-sizing.md §1.1): 3 `l3_margin` + 3
    `classifier_logit`, all sharing one tiny untrained model per objective
    (distinct `checkpoint_seed` labels only -- a unit test does not need
    three distinct weight sets to exercise the schema), + 1 `l2_exact`."""
    torch.manual_seed(0)
    energy = EnergyModel(arm="global", architecture=TINY_ARCH)
    torch.manual_seed(1)
    clf = BinaryClassifier(architecture=TINY_ARCH)
    built: list[_ModelSlot] = []
    for seed in ("0", "1", "2"):
        built.append(
            _ModelSlot(objective="l3_margin", checkpoint_seed=seed, model=energy, model_hash=f"e{seed}", config_hash="cfg")
        )
    for seed in ("0", "1", "2"):
        built.append(
            _ModelSlot(objective="classifier_logit", checkpoint_seed=seed, model=clf, model_hash=f"c{seed}", config_hash="cfg")
        )
    built.append(_ModelSlot(objective="l2_exact", checkpoint_seed="none", model=None, model_hash="", config_hash="cfg"))
    return tuple(built)


def _run_core(tmp_path, slots, **kwargs):
    return _run_synthesis_core(
        _SPEC_LOOKUP, _REPAIR_INSTANCES, _PLANNING_INSTANCES, slots,
        shard_dir=tmp_path / "shards",
        out_csv=tmp_path / "synthesis.csv",
        out_run_config=tmp_path / "synthesis.run_config.json",
        dataset_manifest_hash="manifest-hash",
        base_run_config={},
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. Row count is exactly 63 * n_instances, and the key set matches exactly.
# ---------------------------------------------------------------------------


def test_row_count_and_key_set_match_exactly(tmp_path, slots) -> None:
    summary = _run_core(tmp_path, slots)
    assert summary["rows"] == 63 * _N_ROW_INSTANCES
    assert summary["planning_infeasible_skipped"] == 1
    assert summary["expected_rows"] == 63 * _N_ROW_INSTANCES

    out_csv = tmp_path / "synthesis.csv"
    assert out_csv.exists()
    with out_csv.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames
        rows = list(reader)
    assert fieldnames == list(SYNTHESIS_COLUMNS)
    assert len(rows) == 63 * _N_ROW_INSTANCES

    observed_keys = {
        (r["task"], r["instance_id"], r["objective"], r["search"], r["checkpoint_seed"], int(r["search_seed"]))
        for r in rows
    }
    expected_keys = _expected_synthesis_keys(_REPAIR_INSTANCES, _PLANNING_INSTANCES, slots)
    assert observed_keys == expected_keys
    assert len(observed_keys) == len(rows)  # no duplicate key collapsed two rows into one


# ---------------------------------------------------------------------------
# 2 & 3. checkpoint_seed == "none" iff objective == "l2_exact"; same for
#        model_hash == "" -- over every emitted row.
# ---------------------------------------------------------------------------


def test_checkpoint_seed_and_model_hash_biconditionals(tmp_path, slots) -> None:
    _run_core(tmp_path, slots)
    with (tmp_path / "synthesis.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for row in rows:
        assert (row["checkpoint_seed"] == "none") == (row["objective"] == "l2_exact")
        assert (row["model_hash"] == "") == (row["objective"] == "l2_exact")
    # And both biconditionals are actually exercised, not vacuously true:
    assert any(r["objective"] == "l2_exact" for r in rows)
    assert any(r["objective"] != "l2_exact" for r in rows)


# ---------------------------------------------------------------------------
# 4. Non-applicable fields are "", never 0.
# ---------------------------------------------------------------------------


def test_non_applicable_fields_are_empty_string_not_zero(tmp_path, slots) -> None:
    _run_core(tmp_path, slots)
    with (tmp_path / "synthesis.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    fail_rows = [r for r in rows if r["instance_id"] == "fail:r1"]
    assert fail_rows
    assert all(r["success"] == "False" for r in fail_rows)
    assert all(r["edit_ratio"] == "" for r in fail_rows)  # failed repair -> no ratio

    repair_rows = [r for r in rows if r["task"] == "repair"]
    assert repair_rows
    assert all(r["len_opt"] == "" for r in repair_rows)  # repair row -> no planning field
    assert all(r["goal_reached"] == "" for r in repair_rows)
    assert all(r["tier"] != "" for r in repair_rows)

    planning_rows = [r for r in rows if r["task"] == "planning"]
    assert planning_rows
    assert all(r["d_opt"] == "" for r in planning_rows)  # planning row -> no repair field
    assert all(r["edit_radius"] == "" for r in planning_rows)
    assert all(r["tier"] == "" for r in planning_rows)


# ---------------------------------------------------------------------------
# 5. A successful row re-certifies from its shard-stored trace.
# ---------------------------------------------------------------------------


def test_success_rows_recertify_against_a_fresh_oracle_check(tmp_path, slots) -> None:
    shard_dir = tmp_path / "shards"
    _run_all_cells(_SPEC_LOOKUP, _REPAIR_INSTANCES, _PLANNING_INSTANCES, slots, shard_dir=shard_dir, dataset_manifest_hash="m")

    checked_any = False
    for task, by_id in (("repair", _REPAIR_BY_ID), ("planning", _PLANNING_BY_ID)):
        for instance_id, instance in by_id.items():
            if task == "planning" and not instance.goal_feasible:
                continue
            shard = json.loads(_shard_path(shard_dir, task, instance_id).read_text())
            for row in shard["rows"]:
                if not row["success"]:
                    continue
                checked_any = True
                spec = _SPEC_LOOKUP[instance.spec_id]
                events = tuple(row["snapped_events"])
                states = derive_states(spec.fsm, events)
                assert _trace_hash(events) == row["snapped_trace_hash"]
                assert _states_hash(states) == row["derived_states_hash"]
                if task == "repair":
                    assert check(spec, Trace(events=events)).valid
                    d_found = sum(a != b for a, b in zip(events, instance.start_events))
                    assert d_found <= 3
                else:
                    assert check(spec.planning_spec(), Trace(events=events)).valid
    assert checked_any  # sanity: at least one arm somewhere actually succeeded


# ---------------------------------------------------------------------------
# 6. A corrupted shard set fails the audit and writes no CSV.
# ---------------------------------------------------------------------------


def test_corrupted_shard_fails_the_audit_and_writes_no_csv(tmp_path, slots) -> None:
    _run_core(tmp_path, slots)
    out_csv = tmp_path / "synthesis.csv"
    assert out_csv.exists()
    out_csv.unlink()

    # Corrupt "ok:r1"'s shard: drop one of its 63 rows -- a missing key.
    path = _shard_path(tmp_path / "shards", "repair", "ok:r1")
    payload = json.loads(path.read_text())
    payload["rows"] = payload["rows"][:-1]
    path.write_text(json.dumps(payload))

    with pytest.raises(ValidationError):
        _run_core(tmp_path, slots)
    assert not out_csv.exists()


def test_duplicated_shard_row_also_fails_the_audit(tmp_path, slots) -> None:
    _run_core(tmp_path, slots)
    out_csv = tmp_path / "synthesis.csv"
    out_csv.unlink()

    path = _shard_path(tmp_path / "shards", "planning", "feasible:h4")
    payload = json.loads(path.read_text())
    payload["rows"].append(payload["rows"][0])  # a duplicate key
    path.write_text(json.dumps(payload))

    with pytest.raises(ValidationError):
        _run_core(tmp_path, slots)
    assert not out_csv.exists()


# ---------------------------------------------------------------------------
# 7. Resume: a second --limit run does not recompute completed instances.
# ---------------------------------------------------------------------------


def test_resume_skips_already_completed_instances(tmp_path, slots) -> None:
    first = _run_core(tmp_path, slots, limit=2)
    # limit=2 keeps both repair instances and both planning instances (only
    # 2 exist per task); one planning instance is goal-infeasible and is
    # always skipped, independent of resume.
    assert first["instances_recomputed"] == 3
    assert first["instances_skipped_resume"] == 0
    assert first["planning_infeasible_skipped"] == 1

    second = _run_core(tmp_path, slots, limit=2)
    assert second["instances_recomputed"] == 0
    assert second["instances_skipped_resume"] == 3
    assert second["planning_infeasible_skipped"] == 1
    assert second["partial"] is True


# ---------------------------------------------------------------------------
# 8. Atomicity: the writers use a temp file + os.replace.
# ---------------------------------------------------------------------------


def test_atomic_writers_use_tempfile_and_os_replace() -> None:
    for fn in (_atomic_write_csv, _atomic_write_json):
        src = inspect.getsource(fn)
        assert "mkstemp" in src
        assert "os.replace" in src

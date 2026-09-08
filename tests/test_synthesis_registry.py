"""Tests for `constrained_trace_ebm.synthesis` -- Rock 5's frozen instance
registry (docs/rock5-instance-registry-prereg.md, PROTOCOL.md §6.3).

**Fixtures are hand-verified, not asserted from thin air.** `_error_spec()`
forbids ever entering an absorbing `error` state, reachable only via `req0`;
every other event self-loops at the start state. Under that FSM, a trace's
`d_opt` is *exactly* its count of `req0` occurrences (every position holding
`req0` must change, and no other position ever needs to), a closed form
worked out by hand in the module docstring below each fixture and used to
predict every stratum before running the code under test. The horizon-1 cell
predicts, by the same formula, that no Hamming-1 neighbour of a one-`req0`
trace can ever reach two `req0`s -- the empty-stratum case -- without
needing the real corpus or a `slow` test.

`_feasible_fsm()`/`_one_state_fsm()` give `build_planning_registry` one
trivially reachable goal and one goal no state ever satisfies, so
goal-feasible and goal-infeasible are both exercised without depending on
`shortest_goal_plan`'s own (separately tested) correctness.
"""

from __future__ import annotations

from constrained_trace_ebm.dataset import (
    TEST_STRUCTURAL,
    FrozenCorpus,
    PairRecord,
    RootRecord,
    SpecRecord,
)
from constrained_trace_ebm.fsm import EVENTS, FSM, Spec, Trace, derive_states
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never, Reach
from constrained_trace_ebm.search import min_hamming_repair
from constrained_trace_ebm.synthesis import (
    build_planning_registry,
    build_repair_registry,
)

# ---------------------------------------------------------------------------
# Repair fixture: d_opt(trace) == count of "req0" in it (see module docstring).
# ---------------------------------------------------------------------------


def _error_spec() -> Spec:
    transitions = {
        (1, event): 1 for event in EVENTS
    }  # state 1 ("error") absorbs everything
    transitions[(0, "req0")] = 1
    for event in EVENTS:
        if event != "req0":
            transitions[(0, event)] = 0  # every other event self-loops at state 0
    fsm = FSM(
        n_states=2,
        transitions=transitions,
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"error"})},
    )
    return Spec(fsm=fsm, properties=(Never(frozenset({"error"})),), goal=None)


_ERROR_SPEC = _error_spec()


def _pair(
    pair_hash: str,
    *,
    spec_id: str,
    tier: str,
    horizon: int,
    negative: tuple[str, ...],
    positive: tuple[str, ...],
    spec: Spec,
    fsm_hash: str = "root",
    near_cluster_id: int = 0,
) -> PairRecord:
    return PairRecord(
        pair_hash=pair_hash,
        fsm_hash=fsm_hash,
        spec_id=spec_id,
        tier=tier,
        horizon=horizon,
        witness_index=0,
        split=TEST_STRUCTURAL,
        tuning_split=TEST_STRUCTURAL,
        positive=positive,
        negative=negative,
        spec=spec,
        near_cluster_id=near_cluster_id,
    )


def _repair_corpus() -> FrozenCorpus:
    root = RootRecord(
        fsm_hash="root",
        fsm=_ERROR_SPEC.fsm,
        split=TEST_STRUCTURAL,
        tuning_split=TEST_STRUCTURAL,
    )
    spec_record = SpecRecord(
        spec_id="spec-x", fsm_hash="root", safety_hash="sh", spec=_ERROR_SPEC
    )
    pairs = (
        # One req0 among three events -> d_opt=1; hand-verified full triple below.
        _pair(
            "pair-t1",
            spec_id="spec-x",
            tier="t1",
            horizon=3,
            negative=("req0", "tick", "tick"),
            positive=("tick", "tick", "tick"),
            spec=_ERROR_SPEC,
        ),
        # A single-event trace: every Hamming-1 neighbour *removes* the only
        # req0 (d_opt=0) -- none can reach d_opt=2, so both higher strata are
        # empty by construction, not because the search failed to find them.
        _pair(
            "pair-t2",
            spec_id="spec-x",
            tier="t2",
            horizon=1,
            negative=("req0",),
            positive=("tick",),
            spec=_ERROR_SPEC,
        ),
    )
    return FrozenCorpus(
        manifest={},
        roots={"root": root},
        specs={"spec-x": spec_record},
        pairs=pairs,
        registry=(),
    )


def _hamming(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    return sum(x != y for x, y in zip(a, b))


def test_every_repair_start_is_invalid_at_its_freshly_recomputed_d_opt() -> None:
    instances, _ = build_repair_registry(_repair_corpus())
    assert instances  # sanity: the fixture actually produced something
    for instance in instances:
        assert not check(_ERROR_SPEC, Trace(events=instance.start_events)).valid
        recomputed = min_hamming_repair(_ERROR_SPEC, instance.start_events)
        assert recomputed is not None
        assert recomputed[1] == instance.d_opt


def test_optimal_repair_is_valid_and_exactly_d_opt_away() -> None:
    instances, _ = build_repair_registry(_repair_corpus())
    for instance in instances:
        assert check(_ERROR_SPEC, Trace(events=instance.optimal_repair)).valid
        assert (
            _hamming(instance.optimal_repair, instance.start_events) == instance.d_opt
        )


def test_nested_triple_is_chained_by_one_edit_per_stratum() -> None:
    instances, report = build_repair_registry(_repair_corpus())
    by_id = {i.instance_id: i for i in instances}
    r1, r2, r3 = by_id["pair-t1:r1"], by_id["pair-t1:r2"], by_id["pair-t1:r3"]
    assert (r1.d_opt, r2.d_opt, r3.d_opt) == (1, 2, 3)
    assert _hamming(r2.start_events, r1.start_events) == 1
    assert _hamming(r3.start_events, r2.start_events) == 1
    # cells_total counts both fixture cells even though one contributes a
    # single instance.
    assert report["cells_total"] == 2


def test_instance_ids_are_unique_across_the_registry() -> None:
    instances, _ = build_repair_registry(_repair_corpus())
    ids = [i.instance_id for i in instances]
    assert len(ids) == len(set(ids))


def test_hash_tie_break_is_deterministic_across_rebuilds() -> None:
    corpus = _repair_corpus()
    first, _ = build_repair_registry(corpus)
    second, _ = build_repair_registry(corpus)
    assert first == second


def test_an_unreachable_d_opt_leaves_the_stratum_empty_without_backfill() -> None:
    instances, report = build_repair_registry(_repair_corpus())
    by_id = {i.instance_id: i for i in instances}
    assert "pair-t2:r1" in by_id
    assert (
        "pair-t2:r2" not in by_id and "pair-t2:r3" not in by_id
    )  # no back-fill from a nearby d_opt
    assert report["empty_strata"] == {2: 1, 3: 1}
    assert set(report["empty_stratum_cells"]) == {
        ("spec-x", "t2", 2),
        ("spec-x", "t2", 3),
    }
    assert report["d_opt_histogram"] == {1: 2, 2: 1, 3: 1}
    assert report["budget_infeasible"] == 0
    assert report["duplicate_ids"] == 0


# ---------------------------------------------------------------------------
# Planning fixture: one goal always reachable at step 1, one never reachable.
# ---------------------------------------------------------------------------


def _one_state_fsm() -> FSM:
    return FSM(
        n_states=1,
        transitions={(0, event): 0 for event in EVENTS},
        initial=0,
        labels={0: frozenset()},
    )


def _feasible_fsm() -> FSM:
    transitions = {(1, event): 1 for event in EVENTS}
    transitions[(0, "req0")] = 1
    for event in EVENTS:
        if event != "req0":
            transitions[(0, event)] = 0
    return FSM(
        n_states=2,
        transitions=transitions,
        initial=0,
        labels={0: frozenset(), 1: frozenset({"full"})},
    )


_FEASIBLE_SPEC = Spec(
    fsm=_feasible_fsm(), properties=(), goal=Reach(frozenset({"full"}), 1)
)
_INFEASIBLE_SPEC = Spec(
    fsm=_one_state_fsm(), properties=(), goal=Reach(frozenset({"full"}), 1)
)


def _planning_corpus() -> FrozenCorpus:
    roots = {
        "root-feasible": RootRecord(
            fsm_hash="root-feasible",
            fsm=_FEASIBLE_SPEC.fsm,
            split=TEST_STRUCTURAL,
            tuning_split=TEST_STRUCTURAL,
        ),
        "root-infeasible": RootRecord(
            fsm_hash="root-infeasible",
            fsm=_INFEASIBLE_SPEC.fsm,
            split=TEST_STRUCTURAL,
            tuning_split=TEST_STRUCTURAL,
        ),
    }
    specs = {
        "spec-feasible": SpecRecord(
            spec_id="spec-feasible",
            fsm_hash="root-feasible",
            safety_hash="sh1",
            spec=_FEASIBLE_SPEC,
        ),
        "spec-infeasible": SpecRecord(
            spec_id="spec-infeasible",
            fsm_hash="root-infeasible",
            safety_hash="sh2",
            spec=_INFEASIBLE_SPEC,
        ),
    }
    pairs = (
        _pair(
            "pair-feasible",
            spec_id="spec-feasible",
            tier="t1",
            horizon=3,
            negative=("req0",),
            positive=("req0",),
            spec=_FEASIBLE_SPEC,
            fsm_hash="root-feasible",
            near_cluster_id=1,
        ),
        _pair(
            "pair-infeasible",
            spec_id="spec-infeasible",
            tier="t1",
            horizon=3,
            negative=("tick",),
            positive=("tick",),
            spec=_INFEASIBLE_SPEC,
            fsm_hash="root-infeasible",
            near_cluster_id=2,
        ),
    )
    return FrozenCorpus(manifest={}, roots=roots, specs=specs, pairs=pairs, registry=())


def test_planning_instances_agree_with_the_oracle_and_the_feasibility_split() -> None:
    instances, report = build_planning_registry(_planning_corpus())
    by_id = {i.instance_id: i for i in instances}

    feasible = by_id["spec-feasible:h14"]
    assert feasible.goal_feasible is True
    assert feasible.len_opt is not None and feasible.optimal_plan is not None
    assert check(
        _FEASIBLE_SPEC.planning_spec(), Trace(events=feasible.optimal_plan)
    ).valid
    states = derive_states(_FEASIBLE_SPEC.fsm, feasible.optimal_plan)
    assert _FEASIBLE_SPEC.goal.props <= _FEASIBLE_SPEC.fsm.labels.get(
        states[feasible.len_opt], frozenset()
    )

    infeasible = by_id["spec-infeasible:h14"]
    assert infeasible.goal_feasible is False
    assert infeasible.len_opt is None and infeasible.optimal_plan is None

    assert report["goal_feasible"] == len([i for i in instances if i.goal_feasible])
    assert report["goal_infeasible"] == len(
        [i for i in instances if not i.goal_feasible]
    )
    assert ("spec-infeasible", 14) in report["infeasible_instances"]
    assert report["duplicate_ids"] == 0

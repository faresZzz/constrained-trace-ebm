"""Rock 2 generator tests (PLAN.md "Rock 2"): the frozen priors stay within
declared bounds, every acceptance guard does what it claims, splits never
share a safety identity, and the whole pipeline is deterministic in its seed.

The corpus built here is much smaller than the production default
(`build_corpus`'s own `MIN_TRAIN_HASHES=60` / `MIN_TEST_STRUCTURAL_HASHES=40`
floors, at `horizon=14`, take on the order of a minute): a module-scoped
fixture builds one small corpus and every test reuses it, so the module still
exercises the real floors -- just smaller ones -- rather than weakening any
assertion.
"""

from __future__ import annotations

import json
import random

import pytest

from constrained_trace_ebm.canonical import safety_hash
from constrained_trace_ebm.corpus import (
    GOAL_K_MAX,
    GOAL_K_MIN,
    MIN_HELDOUT_SPECS,
    N_STATES_MAX,
    N_STATES_MIN,
    NEVER_ATOMS_MAX,
    NEVER_ATOMS_MIN,
    RESPOND_K_MAX,
    RESPOND_K_MIN,
    Corpus,
    _all_idle_trace_satisfies_goal,
    _goal_satisfied_within_one_event,
    _split_for_hash,
    accept_spec,
    build_corpus,
    sample_candidate_spec,
    tier_witnesses,
    write_manifest,
)
from constrained_trace_ebm.fsm import ATOMIC_PROPS, FSM, Spec, Trace, handshake
from constrained_trace_ebm.monitors import compile_monitor
from constrained_trace_ebm.oracle import check, violated_property_ids
from constrained_trace_ebm.properties import Never, Reach, RespondWithin
from constrained_trace_ebm.validate import validate_spec
from constrained_trace_ebm.witness import _t3_witness_and_feasible

# PROTOCOL/gate note: every test in this file depends on a module-scoped fixture
# that rebuilds a corpus, so the `slow` marker has to sit at module level -- marking
# individual tests would leave the fixture firing anyway. `pytest` still runs this
# file by default; `pytest -m "not slow"` is the opt-out for the edit/test loop.
pytestmark = pytest.mark.slow

_HORIZON = 8
_MIN_TRAIN = 6
_MIN_TEST_STRUCTURAL = 4
_MAX_ATTEMPTS = 20000


@pytest.fixture(scope="module")
def small_corpus() -> Corpus:
    return build_corpus(
        seed=0,
        horizon=_HORIZON,
        min_train=_MIN_TRAIN,
        min_test_structural=_MIN_TEST_STRUCTURAL,
        max_attempts=_MAX_ATTEMPTS,
    )


def _relabel(spec: Spec, permutation: tuple[int, ...]) -> Spec:
    """`permutation[i]` is the new id of state `i` -- same convention as
    `test_canonical.py`'s helper."""
    fsm = spec.fsm
    return Spec(
        fsm=FSM(
            n_states=fsm.n_states,
            transitions={(permutation[s], e): permutation[t] for (s, e), t in fsm.transitions.items()},
            initial=permutation[fsm.initial],
            labels={permutation[s]: labels for s, labels in fsm.labels.items()},
        ),
        properties=spec.properties,
        goal=spec.goal,
    )


# ---------------------------------------------------------------------------
# sample_candidate_spec: bounds and determinism.
# ---------------------------------------------------------------------------


def test_sample_candidate_spec_respects_declared_bounds() -> None:
    rng = random.Random(1)
    for _ in range(200):
        spec = sample_candidate_spec(rng)
        validate_spec(spec)  # never raises
        assert N_STATES_MIN <= spec.fsm.n_states <= N_STATES_MAX
        assert len(spec.properties) == 2
        never, respond = spec.properties
        assert isinstance(never, Never)
        assert NEVER_ATOMS_MIN <= len(never.props) <= NEVER_ATOMS_MAX
        assert isinstance(respond, RespondWithin)
        assert RESPOND_K_MIN <= respond.k <= RESPOND_K_MAX
        assert spec.goal is not None and isinstance(spec.goal, Reach)
        assert len(spec.goal.props) == 1
        assert GOAL_K_MIN <= spec.goal.k <= GOAL_K_MAX


def test_sample_candidate_spec_is_deterministic_given_the_same_rng_state() -> None:
    rng1 = random.Random(7)
    rng2 = random.Random(7)
    specs1 = [sample_candidate_spec(rng1) for _ in range(10)]
    specs2 = [sample_candidate_spec(rng2) for _ in range(10)]
    assert specs1 == specs2


# ---------------------------------------------------------------------------
# tier_witnesses / accept_spec: hand-crafted structural guard checks.
# ---------------------------------------------------------------------------


def test_tier_witnesses_returns_none_when_never_property_is_structurally_unreachable() -> None:
    """Neither state is ever labelled "error": no amount of sampling can find a
    T2 witness, and `tier_witnesses` must say so rather than search forever."""
    fsm = FSM(
        n_states=2,
        transitions={(0, "tick"): 1, (1, "tick"): 0},
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"})},
    )
    spec = Spec(
        fsm=fsm,
        properties=(Never(frozenset({"error"})), RespondWithin("tick", "idle", 4)),
        goal=Reach(frozenset({"busy"}), 2),
    )
    rng = random.Random(0)
    assert tier_witnesses(spec, 6, rng) is None


def test_accept_spec_rejects_invalid_spec() -> None:
    bad_fsm = FSM(n_states=2, transitions={(0, "tick"): 5}, initial=0, labels={0: frozenset()})  # target out of range
    spec = Spec(
        fsm=bad_fsm,
        properties=(Never(frozenset({"error"})), RespondWithin("tick", "idle", 4)),
        goal=Reach(frozenset({"idle"}), 2),
    )
    assert accept_spec(spec, 6, random.Random(0)) == "invalid_spec"


def test_accept_spec_rejects_unreachable_states() -> None:
    fsm = FSM(
        n_states=3,
        transitions={(0, "tick"): 0, (1, "tick"): 1},  # state 2 (and 1) unreachable from initial state 0
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
    )
    spec = Spec(
        fsm=fsm,
        properties=(Never(frozenset({"error"})), RespondWithin("tick", "busy", 4)),
        goal=Reach(frozenset({"busy"}), 2),
    )
    assert accept_spec(spec, 6, random.Random(0)) == "unreachable_states"


def test_accept_spec_rejects_never_violated_at_initial_state() -> None:
    """Defect 5: a `Never` already holding at the initial state's own labels
    must be rejected explicitly, not left to surface indirectly as
    `missing_tier_witness`."""
    fsm = FSM(
        n_states=2,
        transitions={(0, "tick"): 1, (1, "tick"): 0},
        initial=0,
        labels={0: frozenset({"error"}), 1: frozenset({"busy"})},
    )
    spec = Spec(
        fsm=fsm,
        properties=(Never(frozenset({"error"})), RespondWithin("tick", "busy", 4)),
        goal=Reach(frozenset({"busy"}), 2),
    )
    assert accept_spec(spec, 6, random.Random(0)) == "never_violated_at_initial"


def test_accept_spec_accepts_a_goal_reachable_only_after_an_idle_plus_one_action() -> None:
    """Defect 6: a goal satisfied by a 2-event plan `[idle, goal-edge]` costs 1
    non-idle action but has 2 events, so it is NOT "a trace shorter than two
    steps" (PROTOCOL.md §6) and must not be rejected on that basis."""
    fsm = FSM(
        n_states=3,
        transitions={
            (0, "tick"): 0,  # idle self-loop
            (0, "reset"): 1,  # any single event from initial does not reach the goal
            (1, "req0"): 2,  # goal reached only via a second, different event
            (2, "tick"): 2,
        },
        initial=0,
        labels={0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"grant0", "busy"})},
    )
    spec = Spec(
        fsm=fsm,
        properties=(Never(frozenset({"error"})), RespondWithin("tick", "busy", 4)),
        goal=Reach(frozenset({"grant0"}), 4),
    )
    assert not _goal_satisfied_within_one_event(spec)
    reason = accept_spec(spec, 6, random.Random(0))
    assert reason != "goal_reachable_in_fewer_than_two_steps"


# ---------------------------------------------------------------------------
# Defect 2: T3's witness construction is now exact, like T1/T2.
# ---------------------------------------------------------------------------


def test_t3_witness_index_is_always_a_member_of_its_declared_feasible_set() -> None:
    spec = handshake(k=4)
    for seed in range(30):
        result = _t3_witness_and_feasible(spec, _HORIZON, random.Random(seed))
        assert result is not None
        _events, idx, feasible = result
        assert idx in feasible


def test_t3_witness_positions_span_the_declared_feasible_range() -> None:
    """Defect 2's whole point: T3 witness positions must be drawn uniformly
    over the exact feasible set, not clustered near a fixed early-trigger
    position (the documented pre-fix failure: 42% top-2 share concentrated at
    steps 4-5 out of 14). `handshake(k=4)` at this horizon has more than one
    feasible deadline position (the trigger can fire at different steps), so
    a fixed, non-clustering set of draws must visit more than one of them.
    """
    spec = handshake(k=4)
    first = _t3_witness_and_feasible(spec, _HORIZON, random.Random(0))
    assert first is not None
    _events, _idx, feasible = first
    assert len(feasible) >= 2, "test needs a spec whose T3 feasible set has more than one position"

    observed = {_t3_witness_and_feasible(spec, _HORIZON, random.Random(seed))[1] for seed in range(100)}
    assert observed <= set(feasible)
    assert len(observed) >= 2, f"100 draws only ever landed on {observed} out of declared feasible={feasible}"


# ---------------------------------------------------------------------------
# build_corpus: the guards, splits and determinism, over the small corpus.
# ---------------------------------------------------------------------------


def test_every_spec_passes_validate_and_compiles_under_m_max(small_corpus: Corpus) -> None:
    for r in small_corpus.records:
        validate_spec(r.spec)  # never raises
        compile_monitor(r.spec)  # never raises SpecTooLargeError
        if r.spec.goal is not None:
            compile_monitor(r.spec.planning_spec())


def test_every_spec_has_all_four_tier_witnesses_with_the_claimed_verdicts(small_corpus: Corpus) -> None:
    """Defect 7: every record -- generated or handcrafted -- now carries all
    four tiers unconditionally; the old `arbiter(n_clients=1, ...)` exception
    is excluded from the corpus entirely rather than recorded as `None`."""
    for r in small_corpus.records:
        assert set(r.tier_witnesses) == {"pos", "t1", "t2", "t3"}
        for tier, tw in r.tier_witnesses.items():
            assert len(tw.events) == small_corpus.horizon
            verdict = check(r.spec, Trace(events=tw.events))
            if tier == "pos":
                assert verdict.valid, (r.spec_id, tier)
            elif tier == "t1":
                assert not verdict.valid and verdict.violated == "transition", (r.spec_id, tier, verdict)
            elif tier == "t2":
                assert not verdict.valid and (verdict.violated or "").startswith("never:"), (r.spec_id, tier, verdict)
            else:  # t3
                assert not verdict.valid and (verdict.violated or "").startswith("respond:"), (
                    r.spec_id,
                    tier,
                    verdict,
                )
            assert tw.index == verdict.violation_index
            assert tw.target_property_id == verdict.violated
            if tier != "pos":
                assert tw.index in tw.feasible, (r.spec_id, tier, tw.index, tw.feasible)


def test_c2_eligible_matches_recomputation_via_oracle(small_corpus: Corpus) -> None:
    """Defect 3: `c2_eligible` is a derived field -- recomputing it from
    `oracle.violated_property_ids` on the stored witness events must always
    agree, for every tier of every record."""
    for r in small_corpus.records:
        for tier, tw in r.tier_witnesses.items():
            recomputed = tuple(violated_property_ids(r.spec, Trace(events=tw.events)))
            assert recomputed == tw.violated_property_ids, (r.spec_id, tier)
            assert tw.c2_eligible == (len(recomputed) == 1), (r.spec_id, tier)


def test_goal_non_vacuity_and_tradeoff_hold_for_every_generated_spec(small_corpus: Corpus) -> None:
    generated = [r for r in small_corpus.records if r.spec.goal is not None]
    assert generated, "the small corpus must contain generated (goal-carrying) specs"
    for r in generated:
        goal = r.spec.goal
        initial_labels = r.spec.fsm.labels.get(r.spec.fsm.initial, frozenset())
        assert not (goal.props <= initial_labels), r.spec_id
        assert goal.k <= small_corpus.horizon, r.spec_id
        assert not _all_idle_trace_satisfies_goal(r.spec, small_corpus.horizon), r.spec_id
        # Defect 6: the guard is now event-count-based, not `shortest_goal_plan`
        # cost-based, so `cost_goal_only` itself may legitimately be as low as 1
        # (an `[idle, goal-edge]` plan) -- what must never hold is a 1-event trace
        # already reaching the goal.
        assert not _goal_satisfied_within_one_event(r.spec), r.spec_id
        assert r.cost_goal_only is not None, r.spec_id
        assert r.cost_goal_and_constraints is not None, r.spec_id
        assert r.cost_goal_only < r.cost_goal_and_constraints, r.spec_id


def test_zero_safety_hash_overlap_between_splits(small_corpus: Corpus) -> None:
    """Defect 4: the zero-overlap invariant is keyed on `safety_hash`, the
    actual split key -- not `spec_id` (`planning_hash`), which is a finer,
    goal-inclusive identity."""
    by_split: dict[str, set[str]] = {}
    for r in small_corpus.records:
        by_split.setdefault(r.split, set()).add(r.safety_hash)
    splits = list(by_split)
    for i, a in enumerate(splits):
        for b in splits[i + 1 :]:
            assert by_split[a].isdisjoint(by_split[b]), (a, b, by_split[a] & by_split[b])


def test_two_specs_differing_only_in_goal_share_a_split(small_corpus: Corpus) -> None:
    """Defect 4: two specs with the same FSM and constraints but different
    goals pose the identical verification problem, so they must land in the
    same split -- `safety_hash` excludes the goal precisely so this holds."""
    r = next(r for r in small_corpus.records if r.spec.goal is not None)
    original = r.spec
    other_prop = next(p for p in ATOMIC_PROPS if frozenset({p}) != original.goal.props)
    other_k = GOAL_K_MIN if original.goal.k != GOAL_K_MIN else GOAL_K_MAX
    retargeted = Spec(fsm=original.fsm, properties=original.properties, goal=Reach(frozenset({other_prop}), other_k))

    assert retargeted.goal != original.goal  # the test is only meaningful if the goal actually differs
    assert safety_hash(retargeted) == safety_hash(original)
    assert _split_for_hash(safety_hash(retargeted)) == _split_for_hash(safety_hash(original)) == r.split


def test_splits_meet_their_size_floors(small_corpus: Corpus) -> None:
    train_hashes = {r.safety_hash for r in small_corpus.records if r.split == "train"}
    test_structural_hashes = {r.safety_hash for r in small_corpus.records if r.split == "test_structural"}
    family_param = [r for r in small_corpus.records if r.split == "test_family_param"]

    assert len(train_hashes) >= _MIN_TRAIN
    assert len(test_structural_hashes) >= _MIN_TEST_STRUCTURAL
    # Defect 7: arbiter(n_clients=1, ...) (3 parameterisations) is excluded --
    # 18 - 3 = 15.
    assert len(family_param) == 15
    # Below MIN_HELDOUT_SPECS by construction -- documents why this split can
    # never be a headline stratum (see corpus.py's _handcrafted_family_specs).
    assert len(family_param) < MIN_HELDOUT_SPECS
    assert all(r.spec.goal is None for r in family_param)
    assert not any(r.label.startswith("arbiter(n_clients=1,") for r in family_param)


def test_build_corpus_is_deterministic_in_its_seed() -> None:
    kwargs = {"seed": 42, "horizon": _HORIZON, "min_train": _MIN_TRAIN, "min_test_structural": _MIN_TEST_STRUCTURAL, "max_attempts": _MAX_ATTEMPTS}
    corpus_a = build_corpus(**kwargs)
    corpus_b = build_corpus(**kwargs)
    assert corpus_a.attempts == corpus_b.attempts
    assert corpus_a.acceptance_rate == corpus_b.acceptance_rate
    assert [r.spec_id for r in corpus_a.records] == [r.spec_id for r in corpus_b.records]
    assert [r.safety_hash for r in corpus_a.records] == [r.safety_hash for r in corpus_b.records]
    assert [r.split for r in corpus_a.records] == [r.split for r in corpus_b.records]
    events_a = [{tier: tw.events for tier, tw in r.tier_witnesses.items()} for r in corpus_a.records]
    events_b = [{tier: tw.events for tier, tw in r.tier_witnesses.items()} for r in corpus_b.records]
    assert events_a == events_b


def test_relabelled_copy_of_an_accepted_spec_lands_in_the_same_split(small_corpus: Corpus) -> None:
    r = next(r for r in small_corpus.records if r.split == "train")
    n = r.spec.fsm.n_states
    permutation = list(range(n))
    permutation[0], permutation[-1] = permutation[-1], permutation[0]  # any non-identity relabelling
    relabelled = _relabel(r.spec, tuple(permutation))

    relabelled_hash = safety_hash(relabelled)
    assert relabelled_hash == r.safety_hash  # safety identity survives relabelling
    assert _split_for_hash(relabelled_hash) == r.split  # split assignment is a pure function of that identity


# ---------------------------------------------------------------------------
# write_manifest: byte-stable, well-formed JSON.
# ---------------------------------------------------------------------------


def test_write_manifest_is_deterministic_and_well_formed(small_corpus: Corpus, tmp_path) -> None:
    path_a = tmp_path / "manifest_a.json"
    path_b = tmp_path / "manifest_b.json"
    write_manifest(small_corpus, path_a)
    write_manifest(small_corpus, path_b)
    assert path_a.read_text() == path_b.read_text()  # byte-stable given the same corpus

    data = json.loads(path_a.read_text())
    assert data["seed"] == small_corpus.seed
    assert data["horizon"] == small_corpus.horizon
    assert data["attempts"] == small_corpus.attempts
    assert set(data["graph_stats_by_split"]) == {"train", "test_structural", "test_family_param"}

    # Defect 3: histograms are now nested by label, then tier -- one global
    # histogram would hide a position-only baseline scoring free accuracy on
    # a single label's stratum.
    labels = {r.label for r in small_corpus.records}
    assert set(data["witness_position_histograms"]) == labels
    for label_hist in data["witness_position_histograms"].values():
        assert set(label_hist) == {"pos", "t1", "t2", "t3"}

    assert len(data["excluded_family_parameterisations"]) == 3
    assert all(e["label"].startswith("arbiter(n_clients=1,") for e in data["excluded_family_parameterisations"])

    assert len(data["specs"]) == len(small_corpus.records)
    assert data["specs"] == sorted(data["specs"], key=lambda e: e["spec_id"])  # sorted, byte-stable ordering
    for entry in data["specs"]:
        assert set(entry["tier_witnesses"]) == {"pos", "t1", "t2", "t3"}
        for tw in entry["tier_witnesses"].values():
            assert "index" in tw and "feasible" in tw and "c2_eligible" in tw

"""`arms.py`'s 3x3 cell schema (PROTOCOL.md §6.1, §6.2): `{random, cem, gradient}`
x `{repair, planning}` x `{l3_margin, l2_exact, classifier_logit}`.

The one test that matters most is `test_repair_l2_exact_*_matches_optim_bit_for_bit`
below: `arms.py` generalises `optim.py`'s frozen, pilot-validated machinery, and
if that generalisation drifted from the frozen path on the one cell `optim.py`
already implements, every other cell built the same way would be untrustworthy
too. Everything else pins the properties PROTOCOL.md §6.2 states for every
cell: budget, radius, length, determinism, independence and sign.
"""

from __future__ import annotations

import ast
import inspect
import math
import random

import pytest
import torch

from constrained_trace_ebm.arms import ArmResult, _build_objective, run_arm
from constrained_trace_ebm.config import Architecture
from constrained_trace_ebm.features import (
    encode_events,
    encode_spec,
    hard_state_marginal,
)
from constrained_trace_ebm.fsm import (
    EVENTS,
    FSM,
    SINK,
    Spec,
    Trace,
    derive_states,
    handshake,
)
from constrained_trace_ebm.losses import (
    classifier_bce_loss,
    classifier_energy_equivalent,
    margin_loss,
)
from constrained_trace_ebm.model import BinaryClassifier, EnergyModel
from constrained_trace_ebm.optim import B_EDIT, gradient_repair, random_repair
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never
from constrained_trace_ebm.validate import ValidationError

# ---------------------------------------------------------------------------
# Fixtures -- same `_spec` pattern as tests/test_search.py and tests/test_optim.py.
# ---------------------------------------------------------------------------


def _spec(n_states, transitions, labels, properties, initial=0) -> Spec:
    return Spec(fsm=FSM(n_states=n_states, transitions=transitions, initial=initial, labels=labels), properties=properties)


def _healthy_spec() -> Spec:
    """Fully permissive single-state FSM: every event self-loops, `error` is
    unreachable, `SINK` is structurally unreachable regardless of which events
    are chosen. Used wherever a test needs a well-behaved instance rather than
    a particular repair or plan outcome (`tests/test_optim.py`'s own fixture)."""
    return _spec(1, {(0, event): 0 for event in EVENTS}, {0: frozenset({"idle"})}, (Never(frozenset({"error"})),))


def _impossible_spec() -> Spec:
    """Zero satisfying mass at every horizon -- `tests/test_optim.py`'s own fixture."""
    return _spec(1, {(0, "tick"): 0}, {0: frozenset({"error"})}, (Never(frozenset({"error"})),))


# A 3-state spec with a genuine valid/invalid split, for the sign checks: a
# trace that never leaves "idle" is valid; one that walks through "busy" into
# "error" is not.
NEVER_SPEC = _spec(
    3,
    {(0, "tick"): 0, (0, "req0"): 1, (1, "tick"): 1, (1, "rel0"): 2, (2, "tick"): 2},
    {0: frozenset({"idle"}), 1: frozenset({"busy"}), 2: frozenset({"error"})},
    (Never(frozenset({"error"})),),
)
POS_TRACE = ("tick", "tick", "tick")
NEG_TRACE = ("req0", "rel0", "tick")

TINY_ARCH = Architecture(layers=1, d_model=8, heads=1, d_ff=8, dropout=0.0)

ALL_CELLS = [
    ("repair", "l2_exact"),
    ("repair", "l3_margin"),
    ("repair", "classifier_logit"),
    ("planning", "l2_exact"),
    ("planning", "l3_margin"),
    ("planning", "classifier_logit"),
]
ALL_SEARCHES = ["random", "cem", "gradient"]


def _model_for(objective: str, energy_model: EnergyModel, classifier: BinaryClassifier):
    return {"l2_exact": None, "l3_margin": energy_model, "classifier_logit": classifier}[objective]


@pytest.fixture(scope="module")
def tiny_energy_model() -> EnergyModel:
    """Untrained, tiny-capacity `EnergyModel(arm="global")` -- fast forward
    passes for the structural tests (budget, radius, length, determinism),
    which do not depend on the model having learned anything."""
    torch.manual_seed(0)
    return EnergyModel(arm="global", architecture=TINY_ARCH)


@pytest.fixture(scope="module")
def tiny_classifier() -> BinaryClassifier:
    torch.manual_seed(1)
    return BinaryClassifier(architecture=TINY_ARCH)


@pytest.fixture(scope="module")
def trained_energy_model() -> EnergyModel:
    """`EnergyModel(arm="global")`, briefly overfit on one `NEVER_SPEC`
    pos/neg pair via the frozen `margin_loss` (PLAN.md), so the sign check
    below tests a *real* valid/invalid separation rather than an arbitrary
    fact about an untrained model's random weights."""
    torch.manual_seed(0)
    model = EnergyModel(arm="global", architecture=TINY_ARCH)
    feats = encode_spec(NEVER_SPEC)
    event_dist = torch.stack([encode_events(t) for t in (POS_TRACE, NEG_TRACE)])
    marginal = torch.stack([hard_state_marginal(NEVER_SPEC.fsm, t) for t in (POS_TRACE, NEG_TRACE)])
    step_mask = torch.ones(2, len(POS_TRACE), dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        out = model(
            event_dist=event_dist,
            step_mask=step_mask,
            state_marginal=marginal,
            spec_transitions=feats.transitions.unsqueeze(0).expand(2, -1, -1, -1),
            spec_labels=feats.labels.unsqueeze(0).expand(2, -1, -1),
            spec_properties=feats.properties.unsqueeze(0).expand(2, -1, -1),
            slot_mask=feats.slot_mask.unsqueeze(0).expand(2, -1),
        )
        loss = margin_loss(out.energy[0:1], out.energy[1:2], margin=0.5, alpha=1e-2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model


@pytest.fixture(scope="module")
def trained_classifier() -> BinaryClassifier:
    """`BinaryClassifier`, briefly overfit on the same pair via `classifier_bce_loss`."""
    torch.manual_seed(1)
    clf = BinaryClassifier(architecture=TINY_ARCH)
    feats = encode_spec(NEVER_SPEC)
    event_dist = torch.stack([encode_events(t) for t in (POS_TRACE, NEG_TRACE)])
    marginal = torch.stack([hard_state_marginal(NEVER_SPEC.fsm, t) for t in (POS_TRACE, NEG_TRACE)])
    step_mask = torch.ones(2, len(POS_TRACE), dtype=torch.float64)
    optimizer = torch.optim.Adam(clf.parameters(), lr=0.05)
    for _ in range(300):
        out = clf(
            event_dist=event_dist,
            step_mask=step_mask,
            state_marginal=marginal,
            spec_transitions=feats.transitions.unsqueeze(0).expand(2, -1, -1, -1),
            spec_labels=feats.labels.unsqueeze(0).expand(2, -1, -1),
        )
        loss = classifier_bce_loss(
            classifier_energy_equivalent(out.logit_valid[0:1]),
            classifier_energy_equivalent(out.logit_valid[1:2]),
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    clf.eval()
    return clf


# ---------------------------------------------------------------------------
# 1. Bit-identity against the pilot-validated `optim.py` path -- the test that
#    matters most (module docstring).
# ---------------------------------------------------------------------------

_BIT_IDENTITY_INSTANCES = [
    (_healthy_spec(), ("tick",) * 6),
    (_impossible_spec(), ("tick", "tick", "tick")),
    (handshake(k=4), ("req0",) + ("tick",) * 13),
]
_BIT_IDENTITY_SEEDS = [0, 1, 7, 42, 123]


@pytest.mark.parametrize("spec,a0", _BIT_IDENTITY_INSTANCES, ids=["healthy", "impossible", "handshake"])
@pytest.mark.parametrize("seed", _BIT_IDENTITY_SEEDS)
def test_repair_l2_exact_random_matches_optim_bit_for_bit(spec, a0, seed) -> None:
    outcome = random_repair(spec, a0, random.Random(seed))
    result = run_arm(task="repair", objective="l2_exact", search="random", spec=spec, horizon=len(a0), start=a0, seed=seed)
    assert result.events == outcome.events
    assert result.objective == outcome.objective
    assert result.feu_spent == outcome.feu_spent
    assert result.hamming_from_start == outcome.hamming_from_start


@pytest.mark.parametrize("spec,a0", _BIT_IDENTITY_INSTANCES, ids=["healthy", "impossible", "handshake"])
@pytest.mark.parametrize("seed", _BIT_IDENTITY_SEEDS)
def test_repair_l2_exact_gradient_matches_optim_bit_for_bit(spec, a0, seed) -> None:
    outcome = gradient_repair(spec, a0, random.Random(seed), renorm="bounded")
    result = run_arm(task="repair", objective="l2_exact", search="gradient", spec=spec, horizon=len(a0), start=a0, seed=seed)
    assert result.events == outcome.events
    assert result.objective == outcome.objective
    assert result.feu_spent == outcome.feu_spent
    assert result.hamming_from_start == outcome.hamming_from_start


# ---------------------------------------------------------------------------
# 2. Every arm, every task, every objective: budget, restarts, stop rule.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task,objective", ALL_CELLS)
@pytest.mark.parametrize("search", ALL_SEARCHES)
def test_every_cell_spends_exactly_the_budget(task, objective, search, tiny_energy_model, tiny_classifier) -> None:
    spec = _healthy_spec()
    horizon = 6
    start = ("tick",) * horizon if task == "repair" else None
    model = _model_for(objective, tiny_energy_model, tiny_classifier)
    result = run_arm(task=task, objective=objective, search=search, spec=spec, horizon=horizon, start=start, model=model, seed=0)
    assert isinstance(result, ArmResult)
    assert result.feu_spent == 300
    assert result.restarts == 0
    assert result.stop_rule == "budget_exhaustion"
    assert result.forwards * 1 + result.backwards * 2 == 300


# ---------------------------------------------------------------------------
# 3. Repair: final events always within Hamming B_EDIT of start.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("objective", ["l2_exact", "l3_margin", "classifier_logit"])
@pytest.mark.parametrize("search", ALL_SEARCHES)
def test_repair_events_stay_within_the_hamming_ball(objective, search, tiny_energy_model, tiny_classifier) -> None:
    spec = _healthy_spec()
    start = ("tick",) * 6
    model = _model_for(objective, tiny_energy_model, tiny_classifier)
    result = run_arm(task="repair", objective=objective, search=search, spec=spec, horizon=6, start=start, model=model, seed=3)
    assert result.hamming_from_start is not None
    assert result.hamming_from_start <= B_EDIT


# ---------------------------------------------------------------------------
# 4. Planning: correct length, never enters SINK.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("objective", ["l2_exact", "l3_margin", "classifier_logit"])
@pytest.mark.parametrize("search", ALL_SEARCHES)
def test_planning_events_have_horizon_length_and_never_hit_sink(
    objective, search, tiny_energy_model, tiny_classifier
) -> None:
    spec = _healthy_spec()  # every event legal everywhere -- SINK is structurally unreachable
    horizon = 6
    model = _model_for(objective, tiny_energy_model, tiny_classifier)
    result = run_arm(task="planning", objective=objective, search=search, spec=spec, horizon=horizon, model=model, seed=5)
    assert len(result.events) == horizon
    assert SINK not in derive_states(spec.fsm, result.events)
    assert result.hamming_from_start is None


# ---------------------------------------------------------------------------
# 5. Determinism: same seed -> identical events, twice.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task,objective", ALL_CELLS)
@pytest.mark.parametrize("search", ALL_SEARCHES)
def test_same_seed_is_deterministic(task, objective, search, tiny_energy_model, tiny_classifier) -> None:
    spec = _healthy_spec()
    horizon = 6
    start = ("tick",) * horizon if task == "repair" else None
    model = _model_for(objective, tiny_energy_model, tiny_classifier)
    kwargs = {
        "task": task,
        "objective": objective,
        "search": search,
        "spec": spec,
        "horizon": horizon,
        "start": start,
        "model": model,
    }
    first = run_arm(**kwargs, seed=11)
    second = run_arm(**kwargs, seed=11)
    assert first.events == second.events
    assert first.objective == second.objective


# ---------------------------------------------------------------------------
# 6. Independence: different seeds give different outcomes on a non-trivial instance.
# ---------------------------------------------------------------------------


def test_repair_random_search_seeds_give_at_least_two_distinct_outcomes() -> None:
    spec = handshake(k=4)
    a0 = ("req0",) + ("tick",) * 13
    outcomes = {
        seed: run_arm(task="repair", objective="l2_exact", search="random", spec=spec, horizon=len(a0), start=a0, seed=seed).events
        for seed in (1, 2, 3)
    }
    assert len(set(outcomes.values())) >= 2, f"expected >=2 distinct outcomes across seeds, got {outcomes}"


def test_repair_gradient_search_seeds_give_at_least_two_distinct_outcomes() -> None:
    spec = handshake(k=4)
    a0 = ("req0",) + ("tick",) * 13
    outcomes = {
        seed: run_arm(task="repair", objective="l2_exact", search="gradient", spec=spec, horizon=len(a0), start=a0, seed=seed).events
        for seed in (1, 2, 3)
    }
    assert len(set(outcomes.values())) >= 2, f"expected >=2 distinct outcomes across seeds, got {outcomes}"


# ---------------------------------------------------------------------------
# 7. Sign check: a known-valid trace must score strictly lower than a
#    known-invalid one, for every objective. Inverting a sign in
#    `_build_objective` flips these assertions.
# ---------------------------------------------------------------------------


def test_sign_check_l2_exact() -> None:
    assert check(NEVER_SPEC, Trace(events=POS_TRACE)).valid is True
    assert check(NEVER_SPEC, Trace(events=NEG_TRACE)).valid is False
    _soft_cost, hard_cost = _build_objective("l2_exact", NEVER_SPEC, None)
    valid_score, invalid_score = hard_cost(POS_TRACE), hard_cost(NEG_TRACE)
    assert valid_score < invalid_score, f"l2_exact sign check: valid={valid_score} invalid={invalid_score}"
    assert valid_score == 0.0
    assert math.isinf(invalid_score)


def test_sign_check_l3_margin(trained_energy_model) -> None:
    assert check(NEVER_SPEC, Trace(events=POS_TRACE)).valid is True
    assert check(NEVER_SPEC, Trace(events=NEG_TRACE)).valid is False
    _soft_cost, hard_cost = _build_objective("l3_margin", NEVER_SPEC, trained_energy_model)
    valid_score, invalid_score = hard_cost(POS_TRACE), hard_cost(NEG_TRACE)
    assert valid_score < invalid_score, (
        f"l3_margin sign check: valid E={valid_score} invalid E={invalid_score} "
        f"(higher E must mean more violating, PROTOCOL.md §4.4)"
    )


def test_sign_check_classifier_logit(trained_classifier) -> None:
    assert check(NEVER_SPEC, Trace(events=POS_TRACE)).valid is True
    assert check(NEVER_SPEC, Trace(events=NEG_TRACE)).valid is False
    _soft_cost, hard_cost = _build_objective("classifier_logit", NEVER_SPEC, trained_classifier)
    valid_score, invalid_score = hard_cost(POS_TRACE), hard_cost(NEG_TRACE)
    assert valid_score < invalid_score, (
        f"classifier_logit sign check: valid cost={valid_score} invalid cost={invalid_score} "
        f"(cost is -logit_valid, so higher must mean more violating)"
    )


# ---------------------------------------------------------------------------
# 8. `oracle.check` (L1) must never appear in arms.py.
# ---------------------------------------------------------------------------


def test_arms_module_never_imports_oracle() -> None:
    import constrained_trace_ebm.arms as arms_module

    tree = ast.parse(inspect.getsource(arms_module))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module} | {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    assert not any("oracle" in name for name in imported)


# ---------------------------------------------------------------------------
# 9. Validation: named failures, not silent misbehaviour.
# ---------------------------------------------------------------------------


def test_repair_without_start_raises() -> None:
    with pytest.raises(ValidationError):
        run_arm(task="repair", objective="l2_exact", search="random", spec=_healthy_spec(), horizon=6, seed=0)


def test_planning_with_start_raises() -> None:
    with pytest.raises(ValidationError):
        run_arm(
            task="planning",
            objective="l2_exact",
            search="random",
            spec=_healthy_spec(),
            horizon=6,
            start=("tick",) * 6,
            seed=0,
        )


def test_repair_horizon_mismatch_raises() -> None:
    with pytest.raises(ValidationError):
        run_arm(task="repair", objective="l2_exact", search="random", spec=_healthy_spec(), horizon=5, start=("tick",) * 6, seed=0)


def test_l3_margin_without_model_raises() -> None:
    with pytest.raises(ValidationError):
        run_arm(
            task="repair", objective="l3_margin", search="random", spec=_healthy_spec(), horizon=6, start=("tick",) * 6, seed=0
        )


def test_l2_exact_with_model_raises(tiny_energy_model) -> None:
    with pytest.raises(ValidationError):
        run_arm(
            task="repair",
            objective="l2_exact",
            search="random",
            spec=_healthy_spec(),
            horizon=6,
            start=("tick",) * 6,
            model=tiny_energy_model,
            seed=0,
        )


def test_classifier_logit_rejects_an_energy_model(tiny_energy_model) -> None:
    with pytest.raises(ValidationError):
        run_arm(
            task="repair",
            objective="classifier_logit",
            search="random",
            spec=_healthy_spec(),
            horizon=6,
            start=("tick",) * 6,
            model=tiny_energy_model,
            seed=0,
        )


def test_l3_margin_rejects_a_non_global_arm() -> None:
    event_only_model = EnergyModel(arm="event_only")
    with pytest.raises(ValidationError):
        run_arm(
            task="repair",
            objective="l3_margin",
            search="random",
            spec=_healthy_spec(),
            horizon=6,
            start=("tick",) * 6,
            model=event_only_model,
            seed=0,
        )


# ---------------------------------------------------------------------------
# Two checks added by the supervisor, because the first draft of this module
# removed them rather than passed them.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("search", ["random", "gradient"])
def test_the_GENERALISED_engine_reproduces_the_pilot_path_bit_for_bit(search: str) -> None:
    """`run_arm` short-circuits the one pilot-validated cell straight to
    `optim.py`, which makes a bit-identity test on `run_arm` a tautology: it
    would compare `optim.f()` against `optim.f()`. That guarantees the shipped
    behaviour but proves nothing about the generalised engine, which is what
    actually runs the other eight cells.

    So this drives `_run_general` **directly**, bypassing the short-circuit, and
    holds it to the frozen path. If the generalisation drifts -- a different RNG
    draw order, a different tie-break, a different budget accounting -- this
    fails while every other test in the file still passes.
    """
    from constrained_trace_ebm.arms import _run_general

    for seed in (0, 1, 7, 20260905):
        spec, start = _healthy_spec(), ("tick",) * 8
        general = _run_general("repair", "l2_exact", search, spec, len(start), start, None, seed)
        reference = (random_repair if search == "random" else gradient_repair)(
            spec, start, random.Random(seed), **({} if search == "random" else {"renorm": "bounded"})
        )
        assert general["events"] == reference.events, f"seed={seed}, search={search}"
        assert general["objective"] == reference.objective, f"seed={seed}, search={search}"
        assert general["feu_spent"] == reference.feu_spent == 300, f"seed={seed}"
        assert general["hamming_from_start"] == reference.hamming_from_start, f"seed={seed}"


@pytest.mark.parametrize("objective", ["l3_margin", "classifier_logit"])
def test_the_model_objectives_read_the_energy_at_tau_not_at_one(
    objective: str, tiny_energy_model: EnergyModel, tiny_classifier: BinaryClassifier
) -> None:
    """PROTOCOL.md §5 is titled "Relaxation protocol" and opens with
    "temperature-scaled softmax over event logits" -- so the distribution the
    energy is evaluated on is `softmax(z / TAU)`, not `softmax(z)`.

    This is pinned because an earlier draft of `arms.py` dropped `TAU` for the
    two model objectives, and **every other test in this file passed either
    way**. Two things would have been wrong and invisible: the two model arms
    would have searched at `tau = 1.0` while `l2_exact` searched at `0.5`, and
    §5's interior-consistency acceptance (Spearman >= 0.95, soft vs hard) was
    demonstrated *at `tau = 0.5`* -- so the headline C4/C6 cell would have run
    outside the only regime in which this project has shown its soft path
    tracks its hard one.
    """
    from constrained_trace_ebm.arms import TAU, _build_objective

    model = _model_for(objective, tiny_energy_model, tiny_classifier)
    soft_cost, _ = _build_objective(objective, NEVER_SPEC, model)
    torch.manual_seed(3)
    z = torch.randn(len(POS_TRACE), len(EVENTS), dtype=torch.float64) * 1.5

    at_tau = _reference_soft_cost(objective, model, NEVER_SPEC, torch.softmax(z / TAU, dim=-1))
    at_one = _reference_soft_cost(objective, model, NEVER_SPEC, torch.softmax(z, dim=-1))
    assert not math.isclose(at_tau, at_one, rel_tol=1e-9), (
        "fixture too flat to tell the two readings apart -- the test would not detect the bug"
    )
    assert math.isclose(soft_cost(z).item(), at_tau, rel_tol=1e-12), (
        f"{objective}: soft cost {soft_cost(z).item()} matches the tau=1 reading {at_one}, "
        f"not the frozen tau={TAU} reading {at_tau}"
    )


def _reference_soft_cost(objective, model, spec, event_dist: torch.Tensor) -> float:
    """The model objective recomputed here from scratch, so the assertion above
    does not lean on the same code path it is checking."""
    from constrained_trace_ebm.features import state_marginal

    feats = encode_spec(spec)
    out = model(
        event_dist=event_dist.unsqueeze(0),
        step_mask=torch.ones((1, event_dist.shape[0]), dtype=torch.float64),
        state_marginal=state_marginal(spec.fsm, event_dist).unsqueeze(0),
        spec_transitions=feats.transitions.unsqueeze(0),
        spec_labels=feats.labels.unsqueeze(0),
        spec_properties=feats.properties.unsqueeze(0),
        slot_mask=feats.slot_mask.unsqueeze(0),
    )
    if objective == "l3_margin":
        return out.energy[0].item()
    return classifier_energy_equivalent(out.logit_valid)[0].item()

"""§6.2's search arms are frozen machinery (PROTOCOL.md §6.1, §6.2): every
number here -- the ball radius, the FEU budget, Adam's hyperparameters -- is
pre-registered, so the tests exist to pin the *implementation* of that text
down, not to explore alternatives.

`test_end_to_end_repair_search_on_a_real_instance` is deliberately not an
assertion that gradient search succeeds -- PROTOCOL.md §6.2 measures which arm
is better, so a test that required one arm to win would beg the question.
"""

from __future__ import annotations

import inspect
import math
import random
import time

import pytest
import torch

from constrained_trace_ebm.fsm import EVENTS, FSM, Spec, Trace, handshake
from constrained_trace_ebm.optim import (
    B_EDIT,
    FEU_BUDGET,
    GRADIENT_STEPS,
    RELAX_M,
    SearchOutcome,
    _draw_from_prior,
    _hamming,
    _radius_project,
    _relax,
    _snap,
    gradient_repair,
    random_repair,
)
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.properties import Never
from constrained_trace_ebm.search import min_hamming_repair
from constrained_trace_ebm.validate import ValidationError


def _spec(n_states, transitions, labels, properties, initial=0) -> Spec:
    return Spec(fsm=FSM(n_states=n_states, transitions=transitions, initial=initial, labels=labels), properties=properties)


def _healthy_spec() -> Spec:
    """Fully permissive single-state FSM: every event self-loops and `error` is
    unreachable, so `Never({"error"})` is satisfied by literally every trace of
    every length. Used where a test only needs the search machinery to run
    smoothly (no structural `-inf`), not any particular repair outcome."""
    return _spec(
        1,
        {(0, event): 0 for event in EVENTS},
        {0: frozenset({"idle"})},
        (Never(frozenset({"error"})),),
    )


def _impossible_spec() -> Spec:
    """The satisfying set is empty at *every* horizon: `Never({"error"})` is
    already violated at the sole state, so no event distribution -- hard or
    soft -- ever lands back in the accepting set. Same fixture idea as
    `tests/test_soft.py`'s `test_forbidden_initial_state_has_zero_mass_under_every_law`."""
    return _spec(1, {(0, "tick"): 0}, {0: frozenset({"error"})}, (Never(frozenset({"error"})),))


# ---------------------------------------------------------------------------
# 1. Discrete prior.
# ---------------------------------------------------------------------------


def test_prior_draws_stay_in_the_ball_and_differ_from_start() -> None:
    a0 = ("req0", "tick", "rel0", "tick", "req1", "tick")
    rng = random.Random(0)
    seen_d = set()
    for _ in range(500):
        draw = _draw_from_prior(a0, B_EDIT, rng)
        d = _hamming(draw, a0)
        assert 1 <= d <= B_EDIT
        assert draw != a0
        for t in range(len(a0)):
            if draw[t] != a0[t]:
                assert draw[t] in EVENTS
        seen_d.add(d)
    assert seen_d == {1, 2, 3}


def test_prior_rejects_a_radius_larger_than_the_trace() -> None:
    with pytest.raises(ValidationError):
        random_repair(_healthy_spec(), ("tick", "tick"), random.Random(0))


# ---------------------------------------------------------------------------
# 2. Interior relaxation.
# ---------------------------------------------------------------------------


def test_relax_puts_favoured_symbol_at_plus_m_and_argmax_recovers_it() -> None:
    candidate = ("req0", "tick", "rel1", "reset")
    z = _relax(candidate)
    assert z.shape == (4, len(EVENTS))
    for t, event in enumerate(candidate):
        for e_idx, e in enumerate(EVENTS):
            expected = RELAX_M if e == event else 0.0
            assert z[t, e_idx].item() == pytest.approx(expected)
    assert tuple(EVENTS[i] for i in torch.argmax(z, dim=-1).tolist()) == candidate


# ---------------------------------------------------------------------------
# 3. Radius projection.
# ---------------------------------------------------------------------------


def test_radius_projection_keeps_at_most_r_positions_free() -> None:
    a0 = ("req0",) * 6
    start_logits = _relax(a0)
    z = torch.randn(6, len(EVENTS), generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    projected = _radius_project(z, start_logits, a0, 3)
    differing = sum(1 for t in range(6) if not torch.equal(projected[t], start_logits[t]))
    assert differing <= 3


def test_radius_projection_hand_built_keeps_three_largest_deviations() -> None:
    """5 positions, each pushed away from `a0` by a distinct, increasing
    amount; the projection to r=3 must keep exactly the 3 largest and reset
    the 2 smallest back to `a0`'s own logits."""
    a0 = ("req0",) * 5
    start_logits = _relax(a0)
    req0_idx, tick_idx = EVENTS.index("req0"), EVENTS.index("tick")
    magnitudes = [0.1, 0.5, 1.0, 2.0, 5.0]  # deviation strictly increases with position index
    z = start_logits.clone()
    for t, m in enumerate(magnitudes):
        z[t, req0_idx] = 0.0
        z[t, tick_idx] = m
    projected = _radius_project(z, start_logits, a0, 3)
    for t in (2, 3, 4):  # three largest deviations: stay free (unchanged from z)
        assert torch.allclose(projected[t], z[t])
    for t in (0, 1):  # two smallest: reset to a0's start logits
        assert torch.allclose(projected[t], start_logits[t])


# ---------------------------------------------------------------------------
# 4. Snap.
# ---------------------------------------------------------------------------


def test_snap_of_in_ball_iterate_is_in_the_ball() -> None:
    a0 = ("req0",) * 6
    candidate = _draw_from_prior(a0, 3, random.Random(3))
    snapped = _snap(_relax(candidate), a0, 3)
    assert snapped == candidate  # argmax of a pure relaxation recovers it exactly
    assert _hamming(snapped, a0) <= 3


def test_snap_reverts_smallest_deviation_excess_positions_to_exactly_r() -> None:
    """All 5 positions argmax away from `a0` (to "tick"), with a known,
    increasing deviation order; snapping to r=3 must revert the 2
    smallest-deviation positions and land at exactly 3 differences."""
    a0 = ("req0",) * 5
    tick_idx = EVENTS.index("tick")
    magnitudes = [0.1, 0.5, 1.0, 2.0, 5.0]
    z = torch.zeros(5, len(EVENTS), dtype=torch.float64)
    for t, m in enumerate(magnitudes):
        z[t, tick_idx] = m
    snapped = _snap(z, a0, 3)
    assert _hamming(snapped, a0) == 3
    assert snapped[0] == a0[0] and snapped[1] == a0[1]  # smallest deviations: reverted
    assert snapped[2] == snapped[3] == snapped[4] == "tick"  # largest three: kept


# ---------------------------------------------------------------------------
# 5. FEU accounting.
# ---------------------------------------------------------------------------


def test_both_arms_spend_exactly_the_budget() -> None:
    spec = _healthy_spec()
    a0 = ("tick",) * 6
    random_outcome = random_repair(spec, a0, random.Random(42))
    assert random_outcome.feu_spent == FEU_BUDGET

    gradient_outcome = gradient_repair(spec, a0, random.Random(42))
    assert gradient_outcome.feu_spent == FEU_BUDGET
    assert gradient_outcome.feu_spent == GRADIENT_STEPS * 3


# ---------------------------------------------------------------------------
# 6. Determinism.
# ---------------------------------------------------------------------------


def test_random_arm_is_deterministic_given_a_seed() -> None:
    spec, a0 = _healthy_spec(), ("tick",) * 6
    assert random_repair(spec, a0, random.Random(7)) == random_repair(spec, a0, random.Random(7))


@pytest.mark.parametrize("renorm", ["sharpening", "bounded"])
def test_gradient_arm_is_deterministic_given_a_seed(renorm: str) -> None:
    spec, a0 = _healthy_spec(), ("tick",) * 6
    out1 = gradient_repair(spec, a0, random.Random(7), renorm=renorm)
    out2 = gradient_repair(spec, a0, random.Random(7), renorm=renorm)
    assert out1 == out2


# ---------------------------------------------------------------------------
# 7. The -inf guard.
# ---------------------------------------------------------------------------


def test_nonfinite_instance_is_flagged_not_silently_searched() -> None:
    spec = _impossible_spec()
    a0 = ("tick", "tick", "tick")

    random_outcome = random_repair(spec, a0, random.Random(1))
    assert random_outcome.nonfinite_evals == 1
    assert random_outcome.feu_spent == 0
    assert random_outcome.events == a0
    assert not math.isfinite(random_outcome.initial_objective)
    assert not math.isfinite(random_outcome.objective)

    gradient_outcome = gradient_repair(spec, a0, random.Random(1))
    assert gradient_outcome.nonfinite_evals == 1
    assert gradient_outcome.feu_spent == 0
    assert gradient_outcome.events == a0
    assert not math.isfinite(gradient_outcome.initial_objective)


# ---------------------------------------------------------------------------
# 8. End-to-end sanity on one real instance.
# ---------------------------------------------------------------------------


def test_optim_module_never_imports_oracle() -> None:
    """A structural guarantee that L1 cannot leak into selection: parse the
    module's own import statements, rather than trust a docstring's claim (the
    docstring itself says the word "oracle" while explaining this, so a raw
    substring search would false-positive on its own explanation)."""
    import ast

    import constrained_trace_ebm.optim as optim_module

    tree = ast.parse(inspect.getsource(optim_module))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    } | {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names
    }
    assert not any("oracle" in name for name in imported)


def test_end_to_end_repair_search_on_a_real_instance() -> None:
    spec = handshake(k=4)
    a0 = ("req0",) + ("tick",) * 13  # opens the RespondWithin obligation, then stalls forever
    assert check(spec, Trace(events=a0)).valid is False

    optimum = min_hamming_repair(spec, a0)
    assert optimum is not None
    d_opt = optimum[1]
    assert d_opt <= B_EDIT

    timings: dict[str, float] = {}
    outcomes: dict[str, SearchOutcome] = {}

    t0 = time.perf_counter()
    outcomes["random"] = random_repair(spec, a0, random.Random(123))
    timings["random"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    outcomes["gradient_sharpening"] = gradient_repair(spec, a0, random.Random(123), renorm="sharpening")
    timings["gradient_sharpening"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    outcomes["gradient_bounded"] = gradient_repair(spec, a0, random.Random(123), renorm="bounded")
    timings["gradient_bounded"] = time.perf_counter() - t0

    print(f"\nd_opt={d_opt}")
    for name, outcome in outcomes.items():
        assert outcome.hamming_from_start <= B_EDIT, name
        # oracle.check is consulted here -- after the search has already
        # committed to `outcome.events` -- and nowhere inside optim.py itself.
        verdict = check(spec, Trace(events=outcome.events))
        print(
            f"{name}: success={verdict.valid} d_found={outcome.hamming_from_start} "
            f"objective={outcome.objective} initial={outcome.initial_objective} "
            f"best_soft={outcome.best_soft_objective} steps_improved={outcome.steps_improved} "
            f"nonfinite_evals={outcome.nonfinite_evals} feu={outcome.feu_spent} "
            f"wall_ms={timings[name] * 1000:.1f}"
        )

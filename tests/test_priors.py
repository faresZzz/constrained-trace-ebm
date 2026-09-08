"""Rock 5's two additions to `PROTOCOL.md` §6.2's search primitives: the CEM
arm's ball projection and the planning prior `pi_plan`.

The repair prior, relaxation, radius projection and snap are **not** tested here
-- they live in `optim.py` and are covered by `tests/test_optim.py`. This module
covers only what `optim.py` does not have, and pins the two binding readings
recorded in `docs/rock5-registry-sizing.md` §4: the CEM projection ranks only
deviating positions, and the planning prior's `-inf` initialisation is Adam-safe.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from constrained_trace_ebm.fsm import EVENTS, FSM, SINK, derive_states
from constrained_trace_ebm.optim import B_EDIT, RELAX_M
from constrained_trace_ebm.priors import planning_prior, project_into_ball
from constrained_trace_ebm.validate import ValidationError

_EVENT_INDEX = {event: i for i, event in enumerate(EVENTS)}


def _fsm(n_states, transitions, initial=0) -> FSM:
    return FSM(
        n_states=n_states,
        transitions=transitions,
        initial=initial,
        labels={s: frozenset() for s in range(n_states)},
    )


# A small FSM whose event support genuinely varies by step: state 0 offers
# req0/reset, then both successors offer only tick forever. So "req0"/"reset"
# have positive marginal only at step 0 and "tick" only from step 1 on --
# small enough that the exact marginals can be hand-computed.
_BRANCH_FSM = _fsm(3, {(0, "req0"): 1, (0, "reset"): 2, (1, "tick"): 1, (2, "tick"): 2})


def _relaxed_categoricals(favoured: tuple[str, ...]) -> torch.Tensor:
    """The categoricals CEM holds at iteration 1: `softmax` of §6.2's interior
    relaxation, `+RELAX_M` on the favoured symbol and `0` elsewhere."""
    z = torch.zeros((len(favoured), len(EVENTS)), dtype=torch.float64)
    for t, e in enumerate(favoured):
        z[t, _EVENT_INDEX[e]] = RELAX_M
    return torch.softmax(z, dim=-1)


# ---------------------------------------------------------------------------
# project_into_ball -- the CEM arm's per-candidate projection.
# ---------------------------------------------------------------------------


def test_project_into_ball_is_the_identity_inside_the_ball() -> None:
    """The property that separates the binding reading from the rejected one.

    A projection must fix every point already in its target set. The rejected
    reading -- ranking all `T` positions rather than the deviating ones -- fails
    exactly here: at CEM's iteration-1 categoricals the highest-probability
    positions are the *non-deviating* ones, so it reverts a candidate's edits
    even when the candidate was already inside the ball, collapsing it toward
    `a0`. Measured, that happens to 61-81 % of candidates.
    """
    start = ("tick",) * 12
    cats = _relaxed_categoricals(start)
    for n_edits in range(B_EDIT + 1):
        candidate = list(start)
        for t in range(n_edits):
            candidate[t * 3] = "req0"
        candidate = tuple(candidate)
        assert project_into_ball(candidate, start, cats) == candidate, n_edits


def test_project_into_ball_keeps_exactly_r_deviations_when_over_budget() -> None:
    start = ("tick",) * 12
    cats = _relaxed_categoricals(start)
    candidate = tuple("req0" if t < 7 else "tick" for t in range(12))
    projected = project_into_ball(candidate, start, cats)
    assert sum(a != b for a, b in zip(projected, start)) == B_EDIT
    # every surviving deviation came from the candidate, never invented
    for t, e in enumerate(projected):
        assert e in (start[t], candidate[t])


def test_project_into_ball_keeps_the_most_probable_deviations_ties_to_lowest_index() -> None:
    start = ("tick",) * 6
    z = torch.zeros((6, len(EVENTS)), dtype=torch.float64)
    # position 4 is the most probable deviation, then 1, then a tie at 0 and 5
    for t, boost in {0: 1.0, 1: 2.0, 4: 5.0, 5: 1.0}.items():
        z[t, _EVENT_INDEX["req0"]] = boost
    cats = torch.softmax(z, dim=-1)
    candidate = ("req0", "req0", "tick", "tick", "req0", "req0")
    projected = project_into_ball(candidate, start, cats)
    kept = {t for t in range(6) if projected[t] != start[t]}
    assert kept == {4, 1, 0}, kept  # 0 beats 5 on the tie, by lowest index


def test_project_into_ball_rejects_a_length_mismatch() -> None:
    with pytest.raises(ValidationError):
        project_into_ball(("tick", "tick"), ("tick",), torch.zeros((2, len(EVENTS)), dtype=torch.float64))


# ---------------------------------------------------------------------------
# pi_plan.
# ---------------------------------------------------------------------------


def test_planning_marginals_sum_to_one_and_are_zero_where_unreachable() -> None:
    prior = planning_prior(_BRANCH_FSM, horizon=4)
    rows = prior.marginals.sum(dim=-1)
    assert torch.allclose(rows, torch.ones_like(rows), atol=1e-12)
    # step 0: only req0 and reset are defined at state 0, each at exactly 1/2
    assert prior.marginals[0, _EVENT_INDEX["req0"]].item() == pytest.approx(0.5)
    assert prior.marginals[0, _EVENT_INDEX["reset"]].item() == pytest.approx(0.5)
    assert prior.marginals[0, _EVENT_INDEX["tick"]].item() == 0.0
    # steps 1+: only tick is defined from either successor
    for t in (1, 2, 3):
        assert prior.marginals[t, _EVENT_INDEX["tick"]].item() == pytest.approx(1.0)
        assert prior.marginals[t, _EVENT_INDEX["req0"]].item() == 0.0


def test_planning_draw_never_blocks_and_never_sinks() -> None:
    prior = planning_prior(_BRANCH_FSM, horizon=8)
    rng = np.random.default_rng(0)
    for _ in range(300):
        events = prior.draw(rng)
        assert len(events) == 8
        states = derive_states(_BRANCH_FSM, events)
        assert SINK not in states, events


def test_planning_draw_is_deterministic_given_the_same_seed() -> None:
    prior = planning_prior(_BRANCH_FSM, horizon=6)
    a = prior.draw(np.random.default_rng(20260905))
    b = prior.draw(np.random.default_rng(20260905))
    assert a == b


def test_init_logits_carry_minus_inf_and_adam_never_produces_nan() -> None:
    """§6.2 initialises the planning gradient arm at `log(marginals)`, which is
    `-inf` wherever an event is unreachable. `docs/rock5-registry-sizing.md` §4.3
    measured that benign; this pins it so a later "fix" (a clamp, an epsilon)
    cannot silently widen the frozen search space without failing a test."""
    prior = planning_prior(_BRANCH_FSM, horizon=4)
    z0 = prior.init_logits()
    assert torch.isinf(z0).any() and (z0[z0 == float("-inf")] < 0).all()
    frozen_out = torch.isinf(z0) & (z0 < 0)

    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.1, betas=(0.9, 0.999))
    weights = torch.arange(len(EVENTS), dtype=torch.float64)
    for _ in range(3):
        opt.zero_grad()
        (torch.softmax(torch.log_softmax(z, dim=-1) / 0.5, dim=-1) * weights).sum().backward()
        opt.step()
        with torch.no_grad():
            z.copy_(torch.log_softmax(z, dim=-1))
    assert not torch.isnan(z).any()
    assert torch.isinf(z.detach()[frozen_out]).all(), "a zero-marginal coordinate escaped -inf"


def test_planning_prior_names_the_state_when_the_walk_would_block() -> None:
    dead_end = _fsm(2, {(0, "tick"): 1})  # state 1 has no outgoing edge at all
    with pytest.raises(ValidationError, match="admits no viable event"):
        planning_prior(dead_end, horizon=3)

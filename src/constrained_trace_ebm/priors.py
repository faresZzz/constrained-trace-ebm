"""Rock 5's two additions to PROTOCOL.md §6.2's search primitives.

`optim.py` already implements §6.2 for `task = repair`: the discrete prior
`pi(a0, r)`, the interior relaxation, the radius projection, the argmax snap,
and the two arms the R3.0b pilot validated. **Nothing here re-implements any of
that.** The frozen constants live in `optim.py` and are re-exported below so
there is exactly one source of truth per constant -- the same discipline R2
applies to `derive_states`.

Two things §6.2 needs that `optim.py` does not have, because the pilot was a
repair-only, L2-only experiment:

1. **The CEM arm's per-candidate ball projection.** `optim.py` has no CEM arm,
   so it has no projection for a *sampled* candidate -- only the gradient arm's
   projection of a soft *iterate*. The two are different operations.
2. **The planning prior `pi_plan`.** `task = planning` supplies neither a start
   trace nor a radius, so none of the repair primitives apply to it.

*Provenance note.* An earlier draft of this module duplicated `optim.py`'s
relaxation, radius projection and snap. Before the duplicate was removed the two
independent implementations were differential-tested against each other over 300
random instances at horizons 14, 22 and 30: **zero disagreements** on all three
operations. The duplicate is gone -- two implementations of one frozen rule is
the failure mode this project guards against -- but the agreement is recorded,
because it is a real cross-validation of how §6.2's text was read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from constrained_trace_ebm.fsm import EVENTS, FSM
from constrained_trace_ebm.optim import B_EDIT, RELAX_M, TAU
from constrained_trace_ebm.validate import ValidationError

# `witness._can_walk_table` is private, and reusing it is what PROTOCOL.md §6.2
# mandates rather than merely permits: "The predicate is the same backward
# legal-suffix table the exact witness construction already uses (§1.6), so no
# new machinery and no new tolerance is introduced."
from constrained_trace_ebm.witness import _can_walk_table

__all__ = [
    "B_EDIT",
    "RELAX_M",
    "TAU",
    "PlanningPrior",
    "planning_prior",
    "project_into_ball",
]

_EVENT_INDEX = {event: i for i, event in enumerate(EVENTS)}
_DTYPE = torch.float64


def project_into_ball(
    candidate: Sequence[str],
    start: Sequence[str],
    categoricals: torch.Tensor,
    r: int = B_EDIT,
) -> tuple[str, ...]:
    """The CEM arm's per-candidate ball projection (PROTOCOL.md §6.2).

    §6.2: "Every sampled candidate is **projected into the ball** by keeping the
    `r` positions whose sampled symbol is most probable under the current
    categoricals and reverting the remainder to `a0`."

    That sentence admits two readings, and the binding one is fixed in
    `docs/rock5-registry-sizing.md` §4.4: rank **only the deviating** positions
    -- those where `candidate[t] != start[t]` -- by `categoricals[t][candidate[t]]`
    descending, ties to the lowest index, keep the top `r`, and revert every
    other deviating position to `start`. Non-deviating positions are untouched.

    So this is the **identity** whenever `candidate` already lies in the ball,
    which is what makes it a projection. The rejected reading ranks all `T`
    positions; measured at the frozen constants it collapses 61.3 % / 74.5 % /
    81.2 % of candidates back to exactly `a0` at horizons 14 / 22 / 30, leaving a
    mean of 0.20-0.43 surviving edits out of a radius of 3 -- the same failure
    §6.2 calls "a decisive protocol error" for the additive-noise prior.
    """
    if len(candidate) != len(start):
        raise ValidationError(f"candidate length {len(candidate)} != start length {len(start)}")
    deviating = [t for t in range(len(candidate)) if candidate[t] != start[t]]
    if len(deviating) <= r:
        return tuple(candidate)
    ranked = sorted(deviating, key=lambda t: (-categoricals[t, _EVENT_INDEX[candidate[t]]].item(), t))
    reverted = set(ranked[r:])
    return tuple(start[t] if t in reverted else candidate[t] for t in range(len(candidate)))


@dataclass(frozen=True)
class PlanningPrior:
    """PROTOCOL.md §6.2, `task = planning`: the discrete prior `pi_plan` plus the
    exact per-position marginals every arm initialises at. No start trace, no
    radius, and therefore **no projection step in any arm**."""

    fsm: FSM
    horizon: int
    marginals: torch.Tensor  # [horizon, len(EVENTS)], float64, each row sums to 1

    def draw(self, rng: np.random.Generator) -> tuple[str, ...]:
        """The sequential walk: from `fsm.initial`, at each step draw uniformly
        among the events both defined at the current state and from which a legal
        completion of the remaining horizon exists. The walk never blocks -- that
        is the whole point of the viability condition (§6.2), which exists so no
        rejection loop and no undeclared positional bias is reintroduced."""
        can_walk = _can_walk_table(self.fsm, self.horizon)
        state = self.fsm.initial
        events: list[str] = []
        for t in range(self.horizon):
            viable = _viable_events(self.fsm, state, t, self.horizon, can_walk)
            event = viable[int(rng.integers(len(viable)))]
            events.append(event)
            state = self.fsm.transitions[(state, event)]
        return tuple(events)

    def init_logits(self) -> torch.Tensor:
        """`log(marginals)` -- and it **contains `-inf`** wherever a marginal is
        exactly zero, which is correct and measured safe
        (`docs/rock5-registry-sizing.md` §4.3): under `log_softmax` the gradient
        at such a coordinate is exactly `0.0` and Adam's update is exactly `0.0`,
        so no `NaN` arises and the coordinate stays `-inf` for all 100 steps.

        Not clamped, not epsilon'd. Clamping would silently widen the frozen
        search space: an event with zero `pi_plan` marginal is one that no
        reachable state at that position admits, and random and CEM cannot reach
        it either, so all three arms stay confined to the same support."""
        return torch.log(self.marginals)


def _viable_events(fsm: FSM, state: int, step: int, horizon: int, can_walk: list[set[int]]) -> list[str]:
    """Events defined at `state` from which a legal completion of the remaining
    `horizon - step - 1` steps exists, per the backward legal-suffix table."""
    still_viable = can_walk[horizon - step - 1]
    return [
        e for e in EVENTS if (state, e) in fsm.transitions and fsm.transitions[(state, e)] in still_viable
    ]


def planning_prior(fsm: FSM, horizon: int) -> PlanningPrior:
    """Builds `pi_plan`'s exact per-position marginals by forward dynamic
    programming over `(step, state)` -- **exactly, not by sampling**, which
    PROTOCOL.md §6.2 states explicitly.

    Raises `ValidationError` if any reachable state at any step admits no viable
    event: "with it the walk never blocks" is a claim about every instance, not a
    hope, so a violation is reported by name rather than silently renormalised
    away."""
    can_walk = _can_walk_table(fsm, horizon)
    marginals = torch.zeros((horizon, len(EVENTS)), dtype=_DTYPE)
    state_mass: dict[int, float] = {fsm.initial: 1.0}
    for t in range(horizon):
        next_mass: dict[int, float] = {}
        for state, mass in state_mass.items():
            viable = _viable_events(fsm, state, t, horizon, can_walk)
            if not viable:
                raise ValidationError(
                    f"planning_prior: state {state} at step {t} admits no viable event "
                    f"(horizon={horizon}) -- PROTOCOL.md §6.2's walk must never block"
                )
            weight = mass / len(viable)
            for event in viable:
                marginals[t, _EVENT_INDEX[event]] += weight
                target = fsm.transitions[(state, event)]
                next_mass[target] = next_mass.get(target, 0.0) + weight
        state_mass = next_mass
    return PlanningPrior(fsm=fsm, horizon=horizon, marginals=marginals)

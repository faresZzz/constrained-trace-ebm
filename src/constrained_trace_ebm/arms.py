"""Rock 5's full `task x objective x search` cell schema (PROTOCOL.md §6.1, §6.2).

`optim.py` is frozen, repair-only and L2-only: it implements §6.2 for exactly
one cell (`task="repair"`, objective `l2_exact`), for two arms (`random`,
`gradient`). This module generalises the same search machinery over `task`
(`repair`, `planning`) and `objective` (`l3_margin`, `l2_exact`,
`classifier_logit`), and adds the third arm, `cem`, that `optim.py` never had.

**Nothing here reimplements the frozen math.** The discrete prior draw, the
interior relaxation, the radius projection, the argmax snap and `_hard_objective`
are imported from `optim.py`; the CEM ball projection and the planning prior are
imported from `priors.py`. What is new here is only the generalisation:

- **What varies with `task`** is the search-space mechanics: how a candidate is
  drawn or initialised, how a soft iterate is projected back toward feasibility,
  and how it is snapped to a discrete trace at the end. `_RepairPolicy` and
  `_PlanningPolicy` hold exactly this, and every arm below is written once,
  against whichever policy it is handed.
- **What varies with `objective`** is the cost function alone: a differentiable
  `soft_cost(z)` for the gradient arm, and a `hard_cost(events)` for random and
  CEM (candidates in those two arms are always discrete, so nothing there is
  ever differentiated). `_build_objective` is the one place that dispatches on
  `objective`.

**Every objective applies `TAU`, including the two model ones.** PROTOCOL.md
§6.2's gradient renormalisation freezes `z <- log_softmax(z)` every step
(reading (B), binding) and applies `tau` "where §5 applies it -- when the
objective is *evaluated*". §5 is titled "Relaxation protocol" and opens with
"**Temperature-scaled softmax over event logits**": the tempered softmax **is**
the distribution the energy is evaluated on, which is exactly the `event_dist`
these two objectives consume. So the soft cost reads the model at
`relaxation.tempered(z, TAU) = softmax(z / TAU)`, not at `softmax(z)`, and it
calls §5's own function by name rather than open-coding it.

*Recorded because an earlier draft of this module did the opposite*, arguing
that a probability-consuming objective has "no analogous place to insert tau".
It has one, and it is the only place: dropping `tau` would run the two model
arms at `tau = 1.0` while `l2_exact` ran at `0.5` -- and, more seriously, §5's
interior-consistency acceptance (Spearman >= 0.95 between soft and hard energy
rankings) was demonstrated **at `tau = 0.5`**. Evaluating the search at
`tau = 1.0` would put the headline C4/C6 cell outside the only regime in which
this project has shown its soft path tracks its hard one. `hard_cost` is
unaffected: a discrete candidate is scored at its one-hot vertex, which §5's
vertex-equality clause covers and Rock 3 measured exact to `0.0`.

**Why the `-inf` structural guard `optim.py` uses for `l2_exact` does not
generalise.** That guard exists because `log_satisfaction` is a *provable*
`-inf` exactly when the accepting set is unreachable -- a structural fact about
`(spec, horizon)` alone (`optim.py`'s own docstring, point 3). `EnergyModel` and
`BinaryClassifier` have no analogous exact-zero-mass guarantee: a large energy
or a very negative logit is not a proof of infeasibility, just a bad score. So
the two model objectives are searched for the full budget unconditionally, and
`l2_exact` keeps its guard only by delegating outright to `optim.py` for the
one cell it was pilot-validated on (`task="repair"`, `random`/`gradient`) --
see `_delegate_to_optim` and the bit-identity test in `tests/test_arms.py`.

**Why `nonfinite_evals` is counted differently for discrete and soft costs.**
`l2_exact`'s hard cost is *exactly* `0.0` or `+inf` by design (`_hard_objective`'s
own contract) -- `+inf` there means "this candidate is invalid", not "something
broke", and the ~99% of random draws that score `+inf` are the ordinary,
expected outcome of searching a radius-3 ball. Flagging every one of those as
"non-finite" would make the field report "a candidate failed" 300 times a run
for a completely healthy search. So the discrete arms (`random`, `cem`) count
only `NaN` as a hazard, whatever the objective. The gradient arm scores a
*continuous* relaxation instead, where `optim.py`'s own convention already
treats any non-finite score -- `inf` included -- as a hazard worth reporting
(finite logits should never make `log_satisfaction`, an energy or a logit blow
up), so that check (`not math.isfinite`) is kept exactly as `optim.gradient_repair`
uses it.

**Why an `-inf` entry in the planning gradient's `z_0` (`PlanningPrior.init_logits`)
needs no special handling here.** `docs/rock5-registry-sizing.md` §4.3 measures
this safe for `l2_exact` specifically, but the mechanism it relies on is a
property of `softmax`'s Jacobian, not of `log_satisfaction`: wherever
`softmax(z)_i` is exactly `0.0` in float64, `d softmax(z)_i / d z_i` is also
exactly `0.0`, so *any* differentiable function composed after the softmax --
`log_satisfaction`, `EnergyModel.forward`, `BinaryClassifier.forward` alike --
receives an exactly-zero gradient at that coordinate. The `-inf` entry is
therefore inert for every objective, by the same arithmetic, not by a
per-objective re-measurement.

⛔ **`oracle.check` (L1) is never imported here**, for the same reason
`optim.py` never imports it (see that module's docstring, point 4): selection
inside every arm is by the arm's own objective alone, and a caller wanting an
oracle-confirmed verdict evaluates `ArmResult.events` itself, after the search
has already committed.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from constrained_trace_ebm.features import (
    encode_events,
    encode_spec,
    hard_state_marginal,
    state_marginal,
)
from constrained_trace_ebm.fsm import EVENTS, Spec
from constrained_trace_ebm.losses import classifier_energy_equivalent
from constrained_trace_ebm.model import BinaryClassifier, EnergyModel
from constrained_trace_ebm.monitors import compile_monitor
from constrained_trace_ebm.optim import (
    ADAM_BETAS,
    ADAM_LR,
    B_EDIT,
    FEU_BUDGET,
    GRADIENT_STEPS,
    TAU,
    _draw_from_prior,
    _hamming,
    _hard_objective,
    _radius_project,
    _relax,
    _snap,
    gradient_repair,
    random_repair,
)
from constrained_trace_ebm.priors import (
    PlanningPrior,
    planning_prior,
    project_into_ball,
)
from constrained_trace_ebm.relaxation import snap as relaxation_snap
from constrained_trace_ebm.relaxation import tempered
from constrained_trace_ebm.soft import log_satisfaction
from constrained_trace_ebm.validate import ValidationError

Task = Literal["repair", "planning"]
Objective = Literal["l3_margin", "l2_exact", "classifier_logit"]
Search = Literal["random", "cem", "gradient"]

_EVENT_INDEX = {event: i for i, event in enumerate(EVENTS)}

# CEM (PROTOCOL.md §6.2): population 30, 6 elites, 10 iterations, smoothing
# 0.5, no covariance. 30 * 10 = 300 FEU, one candidate evaluation = 1 FEU.
CEM_POPULATION = 30
CEM_ELITES = 6
CEM_ITERATIONS = 10
CEM_SMOOTHING = 0.5


@dataclass(frozen=True)
class ArmResult:
    """One arm's result on one instance, at any `(task, objective)` cell."""

    events: tuple[str, ...]
    objective: float
    feu_spent: int
    forwards: int
    backwards: int
    candidates: int
    population: int | None
    elites: int | None
    iterations: int | None
    restarts: int
    stop_rule: str
    hamming_from_start: int | None
    wall_seconds: float
    nonfinite_evals: int


# ---------------------------------------------------------------------------
# Task policies: everything that varies with `task`, nothing that varies with
# `objective`. Both classes expose the same seven methods so every arm below
# is written once, against whichever policy `run_arm` builds.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RepairPolicy:
    start: tuple[str, ...]
    r: int
    start_logits: torch.Tensor  # `optim._relax(start)`, precomputed once

    def draw(self, rng: random.Random) -> tuple[str, ...]:
        return _draw_from_prior(self.start, self.r, rng)

    def init_categoricals(self, rng: random.Random) -> torch.Tensor:
        """CEM's repair initialisation (§6.2): "initialised at the relaxed
        start" -- the same interior relaxation the gradient arm starts from,
        turned into a probability row per position via `softmax`."""
        return torch.softmax(_relax(self.draw(rng)), dim=-1)

    def project_candidate(self, candidate: tuple[str, ...], categoricals: torch.Tensor) -> tuple[str, ...]:
        return project_into_ball(candidate, self.start, categoricals, self.r)

    def init_logits(self, rng: random.Random) -> torch.Tensor:
        return _relax(self.draw(rng))

    def radius_project(self, z: torch.Tensor) -> torch.Tensor:
        return _radius_project(z, self.start_logits, self.start, self.r)

    def snap(self, z: torch.Tensor) -> tuple[str, ...]:
        return _snap(z, self.start, self.r)

    def hamming_from_start(self, events: tuple[str, ...]) -> int:
        return _hamming(events, self.start)


@dataclass(frozen=True)
class _PlanningPolicy:
    prior: PlanningPrior

    def draw(self, rng: np.random.Generator) -> tuple[str, ...]:
        return self.prior.draw(rng)

    def init_categoricals(self) -> torch.Tensor:
        return self.prior.marginals  # exact marginals, not a sample (§6.2)

    def project_candidate(self, candidate: tuple[str, ...], categoricals: torch.Tensor) -> tuple[str, ...]:
        del categoricals
        return candidate  # no start, no ball, no projection (§6.2)

    def init_logits(self) -> torch.Tensor:
        return self.prior.init_logits()

    def radius_project(self, z: torch.Tensor) -> torch.Tensor:
        return z  # no radius projection for planning (§6.2)

    def snap(self, z: torch.Tensor) -> tuple[str, ...]:
        return relaxation_snap(z)  # plain argmax; softmax is order-preserving so raw logits are fine

    def hamming_from_start(self, events: tuple[str, ...]) -> None:
        del events


# ---------------------------------------------------------------------------
# Objectives: everything that varies with `objective`, nothing that varies
# with `task`. Spec tensors (`compile_monitor` / `encode_spec`) are compiled
# once here and closed over, reused across all 300 evaluations of the arm.
# ---------------------------------------------------------------------------


def _build_objective(
    objective: Objective, spec: Spec, model: EnergyModel | BinaryClassifier | None
) -> tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[Sequence[str]], float]]:
    if objective == "l2_exact":
        monitor = compile_monitor(spec)

        def soft_cost(z: torch.Tensor) -> torch.Tensor:
            return -log_satisfaction(spec, z / TAU, monitor)

        def hard_cost(events: Sequence[str]) -> float:
            return _hard_objective(spec, events, monitor)

        return soft_cost, hard_cost

    # l3_margin and classifier_logit share one token construction --
    # evaluation._score_trace_under_spec's call shape, mirrored (not
    # imported: that function is private, and recompiles encode_spec on every
    # call, which would defeat "compile once, reuse across all 300 evals").
    assert model is not None  # enforced by run_arm before _build_objective is called
    fsm = spec.fsm
    spec_feats = encode_spec(spec)

    def forward(event_dist: torch.Tensor, marginal: torch.Tensor):
        step_mask = torch.ones((1, event_dist.shape[0]), dtype=torch.float64)
        return model(
            event_dist=event_dist.unsqueeze(0),
            step_mask=step_mask,
            state_marginal=marginal.unsqueeze(0),
            spec_transitions=spec_feats.transitions.unsqueeze(0),
            spec_labels=spec_feats.labels.unsqueeze(0),
            spec_properties=spec_feats.properties.unsqueeze(0),
            slot_mask=spec_feats.slot_mask.unsqueeze(0),
        )

    if objective == "l3_margin":

        def soft_cost(z: torch.Tensor) -> torch.Tensor:
            event_dist = tempered(z, TAU)  # §5: temperature-scaled softmax over event logits
            marginal = state_marginal(fsm, event_dist)
            return forward(event_dist, marginal).energy[0]

        def hard_cost(events: Sequence[str]) -> float:
            with torch.no_grad():
                event_dist = encode_events(events)
                marginal = hard_state_marginal(fsm, events)
                return forward(event_dist, marginal).energy.item()

        return soft_cost, hard_cost

    # classifier_logit -- sign via losses.classifier_energy_equivalent, never inlined.
    def soft_cost(z: torch.Tensor) -> torch.Tensor:
        event_dist = tempered(z, TAU)  # §5: temperature-scaled softmax over event logits
        marginal = state_marginal(fsm, event_dist)
        return classifier_energy_equivalent(forward(event_dist, marginal).logit_valid)[0]

    def hard_cost(events: Sequence[str]) -> float:
        with torch.no_grad():
            event_dist = encode_events(events)
            marginal = hard_state_marginal(fsm, events)
            return classifier_energy_equivalent(forward(event_dist, marginal).logit_valid).item()

    return soft_cost, hard_cost


@contextmanager
def _frozen_eval(model: EnergyModel | BinaryClassifier | None):
    """`model.eval()` (dropout is 0.1 by default, `config.Architecture` --
    leaving it on would make every search non-deterministic given a fixed
    seed) and `requires_grad_(False)` on every parameter, so the gradient
    arm's `loss.backward()` differentiates only `z` and never accumulates
    unused `.grad` on the caller's model. Both are restored on exit, so a
    caller can reuse the same model object for training afterwards."""
    if model is None:
        yield
        return
    was_training = model.training
    grad_state = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        yield
    finally:
        model.train(was_training)
        for p, g in zip(model.parameters(), grad_state):
            p.requires_grad_(g)


# ---------------------------------------------------------------------------
# The three arms, each written once against a policy and an objective.
# ---------------------------------------------------------------------------


def _run_random_search(
    hard_cost: Callable[[Sequence[str]], float], draw: Callable[[], tuple[str, ...]]
) -> tuple[tuple[str, ...], float, int]:
    """300 i.i.d. draws (§6.2), each scored by the hard cost. Ties keep the
    first draw seen (strict `<`), matching `optim.random_repair`."""
    best_candidate: tuple[str, ...] | None = None
    best_score = float("inf")
    nonfinite = 0
    for _ in range(FEU_BUDGET):
        candidate = draw()
        score = hard_cost(candidate)
        if math.isnan(score):  # not `+inf`: see module docstring on nonfinite_evals
            nonfinite += 1
        if best_candidate is None or score < best_score:
            best_score = score
            best_candidate = candidate
    assert best_candidate is not None
    return best_candidate, best_score, nonfinite


def _sample_population(categoricals: torch.Tensor, gen: torch.Generator) -> list[tuple[str, ...]]:
    """`CEM_POPULATION` draws, independently per position, from the current
    per-step categoricals ("no covariance" -- §6.2)."""
    horizon = categoricals.shape[0]
    draws = torch.multinomial(categoricals, CEM_POPULATION, replacement=True, generator=gen)  # [T, population]
    return [tuple(EVENTS[draws[t, i].item()] for t in range(horizon)) for i in range(CEM_POPULATION)]


def _refit_categoricals(old: torch.Tensor, elites: Sequence[tuple[str, ...]]) -> torch.Tensor:
    """"Refit... with smoothing 0.5" (§6.2), read as a plain convex blend
    (an EMA-style update) between the previous categoricals and this
    iteration's elite empirical per-position frequency -- not, e.g., a blend
    toward a uniform prior, which "smoothing" would describe less naturally
    for a refit rule that has to converge toward the elites over iterations."""
    freq = torch.zeros_like(old)
    for events in elites:
        for t, event in enumerate(events):
            freq[t, _EVENT_INDEX[event]] += 1.0
    freq = freq / len(elites)
    return CEM_SMOOTHING * old + (1.0 - CEM_SMOOTHING) * freq


def _run_cem_search(
    policy: _RepairPolicy | _PlanningPolicy,
    hard_cost: Callable[[Sequence[str]], float],
    categoricals0: torch.Tensor,
    gen: torch.Generator,
) -> tuple[tuple[str, ...], float, int, int]:
    categoricals = categoricals0
    best_candidate: tuple[str, ...] | None = None
    best_score = float("inf")
    nonfinite = 0
    candidates_evaluated = 0
    for _ in range(CEM_ITERATIONS):
        population = [policy.project_candidate(c, categoricals) for c in _sample_population(categoricals, gen)]
        scores = []
        for candidate in population:
            score = hard_cost(candidate)
            candidates_evaluated += 1
            if math.isnan(score):
                nonfinite += 1
            scores.append(score)
            if best_candidate is None or score < best_score:
                best_score = score
                best_candidate = candidate
        elite_idx = sorted(range(CEM_POPULATION), key=lambda i: (scores[i], i))[:CEM_ELITES]
        categoricals = _refit_categoricals(categoricals, [population[i] for i in elite_idx])
    assert best_candidate is not None
    return best_candidate, best_score, candidates_evaluated, nonfinite


def _run_gradient_search(
    policy: _RepairPolicy | _PlanningPolicy,
    soft_cost: Callable[[torch.Tensor], torch.Tensor],
    z0: torch.Tensor,
) -> tuple[tuple[str, ...], float, int]:
    """Adam on `z`, `GRADIENT_STEPS` steps, renormalisation reading (B)
    `bounded` (PROTOCOL.md §6.2, binding): `z <- log_softmax(z)` every step,
    `tau` applied only where the objective itself applies it. Scores
    `z_0 .. z_{GRADIENT_STEPS - 1}` (never the post-loop iterate) and keeps
    the best-scoring one, snapped once at the end -- `docs/rock5-registry-
    sizing.md` §4.1's binding reading, exactly as `optim.gradient_repair`
    implements it."""
    z = z0.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=ADAM_LR, betas=ADAM_BETAS)
    best_score = float("inf")
    best_snapshot = z.detach().clone()
    nonfinite = 0
    for _ in range(GRADIENT_STEPS):
        loss = soft_cost(z)
        score = loss.item()
        if not math.isfinite(score):
            nonfinite += 1
        elif score < best_score:
            best_score = score
            best_snapshot = z.detach().clone()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            z.copy_(torch.log_softmax(z, dim=-1))
            z.copy_(policy.radius_project(z))

    snapped = policy.snap(best_snapshot)
    return snapped, best_score, nonfinite


# ---------------------------------------------------------------------------
# Delegation for the one pilot-validated cell: task=repair, objective=l2_exact,
# search in {random, gradient}. Calling straight through to optim.py, rather
# than routing it through the generalised engine above, is what makes the
# bit-identity test in tests/test_arms.py a tautology instead of a hope.
# ---------------------------------------------------------------------------


def _delegate_to_optim(search: Literal["random", "gradient"], spec: Spec, start: tuple[str, ...], seed: int) -> dict:
    rng = random.Random(seed)
    if search == "random":
        outcome = random_repair(spec, start, rng)
        return {
            "events": outcome.events,
            "objective": outcome.objective,
            "feu_spent": outcome.feu_spent,
            "forwards": outcome.feu_spent,
            "backwards": 0,
            "candidates": outcome.feu_spent,
            "population": None,
            "elites": None,
            "iterations": None,
            "restarts": 0,
            "stop_rule": "budget_exhaustion",
            "hamming_from_start": outcome.hamming_from_start,
            "nonfinite_evals": outcome.nonfinite_evals,
        }
    outcome = gradient_repair(spec, start, rng, renorm="bounded")
    steps_done = outcome.feu_spent // 3
    return {
        "events": outcome.events,
        "objective": outcome.objective,
        "feu_spent": outcome.feu_spent,
        "forwards": steps_done,
        "backwards": steps_done,
        "candidates": 0,
        "population": None,
        "elites": None,
        "iterations": None,
        "restarts": 0,
        "stop_rule": "budget_exhaustion",
        "hamming_from_start": outcome.hamming_from_start,
        "nonfinite_evals": outcome.nonfinite_evals,
    }


def _run_general(
    task: Task,
    objective: Objective,
    search: Search,
    spec: Spec,
    horizon: int,
    start: tuple[str, ...] | None,
    model: EnergyModel | BinaryClassifier | None,
    seed: int,
) -> dict:
    soft_cost, hard_cost = _build_objective(objective, spec, model)
    policy: _RepairPolicy | _PlanningPolicy
    if task == "repair":
        assert start is not None
        policy = _RepairPolicy(start=start, r=B_EDIT, start_logits=_relax(start))
    else:
        policy = _PlanningPolicy(prior=planning_prior(spec.fsm, horizon))

    def hamming(events: tuple[str, ...]) -> int | None:
        return policy.hamming_from_start(events) if task == "repair" else None

    if search == "random":
        if task == "repair":
            py_rng = random.Random(seed)
            draw = lambda: policy.draw(py_rng)
        else:
            np_rng = np.random.default_rng(seed)
            draw = lambda: policy.draw(np_rng)
        best_candidate, best_score, nonfinite = _run_random_search(hard_cost, draw)
        return {
            "events": best_candidate,
            "objective": best_score,
            "feu_spent": FEU_BUDGET,
            "forwards": FEU_BUDGET,
            "backwards": 0,
            "candidates": FEU_BUDGET,
            "population": None,
            "elites": None,
            "iterations": None,
            "restarts": 0,
            "stop_rule": "budget_exhaustion",
            "hamming_from_start": hamming(best_candidate),
            "nonfinite_evals": nonfinite,
        }

    if search == "cem":
        torch_gen = torch.Generator().manual_seed(seed)
        categoricals0 = policy.init_categoricals(random.Random(seed)) if task == "repair" else policy.init_categoricals()
        best_candidate, best_score, candidates_evaluated, nonfinite = _run_cem_search(
            policy, hard_cost, categoricals0, torch_gen
        )
        return {
            "events": best_candidate,
            "objective": best_score,
            "feu_spent": FEU_BUDGET,
            "forwards": FEU_BUDGET,
            "backwards": 0,
            "candidates": candidates_evaluated,
            "population": CEM_POPULATION,
            "elites": CEM_ELITES,
            "iterations": CEM_ITERATIONS,
            "restarts": 0,
            "stop_rule": "budget_exhaustion",
            "hamming_from_start": hamming(best_candidate),
            "nonfinite_evals": nonfinite,
        }

    # gradient
    z0 = policy.init_logits(random.Random(seed)) if task == "repair" else policy.init_logits()
    snapped, _best_soft_score, nonfinite = _run_gradient_search(policy, soft_cost, z0)
    return {
        "events": snapped,
        # The post-snap hard score is an evaluation, not search (sizing doc
        # §4.2), same as optim.gradient_repair's own final `_hard_objective`
        # call -- not counted in feu_spent, computed fresh here since the
        # snapped candidate was never scored by hard_cost during the loop.
        "objective": hard_cost(snapped),
        "feu_spent": FEU_BUDGET,
        "forwards": GRADIENT_STEPS,
        "backwards": GRADIENT_STEPS,
        "candidates": 0,
        "population": None,
        "elites": None,
        "iterations": None,
        "restarts": 0,
        "stop_rule": "budget_exhaustion",
        "hamming_from_start": hamming(snapped),
        "nonfinite_evals": nonfinite,
    }


def run_arm(
    *,
    task: Task,
    objective: Objective,
    search: Search,
    spec: Spec,
    horizon: int,
    start: Sequence[str] | None = None,
    model: EnergyModel | BinaryClassifier | None = None,
    seed: int,
) -> ArmResult:
    """Run one `(task, objective, search)` cell on one instance, `seed`-deterministic.

    `start` is required for `task="repair"` (and must be `None` for
    `"planning"`); `model` is required for `objective in ("l3_margin",
    "classifier_logit")` (and must be `None` for `"l2_exact"`, whose cost is
    computed structurally from `spec` alone). See the module docstring for
    what is delegated to `optim.py` outright versus generalised here.
    """
    if task not in ("repair", "planning"):
        raise ValidationError(f"run_arm: task must be 'repair' or 'planning', got {task!r}")
    if objective not in ("l3_margin", "l2_exact", "classifier_logit"):
        raise ValidationError(f"run_arm: unknown objective {objective!r}")
    if search not in ("random", "cem", "gradient"):
        raise ValidationError(f"run_arm: unknown search {search!r}")

    if task == "repair":
        if start is None:
            raise ValidationError("run_arm: task='repair' requires 'start'")
        start = tuple(start)
        if horizon != len(start):
            raise ValidationError(f"run_arm: horizon={horizon} must equal len(start)={len(start)} for task='repair'")
    elif start is not None:
        raise ValidationError("run_arm: task='planning' must not receive 'start'")

    if objective == "l2_exact":
        if model is not None:
            raise ValidationError("run_arm: objective='l2_exact' must not receive a model")
    elif objective == "l3_margin":
        if not isinstance(model, EnergyModel) or model.arm != "global":
            raise ValidationError(f"run_arm: objective='l3_margin' requires EnergyModel(arm='global'), got {model!r}")
    else:  # classifier_logit
        if not isinstance(model, BinaryClassifier):
            raise ValidationError(f"run_arm: objective='classifier_logit' requires a BinaryClassifier, got {model!r}")

    t0 = time.perf_counter()
    with _frozen_eval(model):
        if task == "repair" and objective == "l2_exact" and search in ("random", "gradient"):
            fields = _delegate_to_optim(search, spec, start, seed)  # type: ignore[arg-type]
        else:
            fields = _run_general(task, objective, search, spec, horizon, start, model, seed)
    wall_seconds = time.perf_counter() - t0

    return ArmResult(wall_seconds=wall_seconds, **fields)

"""Samplers at a budget of m x 3T FEU (arms S1, S2; test T10).

    random_sampler(spec, a0, rng, budget)   S1: optim.random_repair as is
    cem_sampler(spec, a0, rng, budget)      S2: the repair CEM loop of arms.py
                                            (population 30, 6 elites, smoothing 0.5),
                                            copied with budget // 30 iterations (at least 1)

arms.py is not touched: its loop is private with a fixed iteration count, so it
is copied here; its helpers (policy, population draw, refit) are imported as is.
One evaluation of a candidate is 1 FEU, as in arms.py.
"""

import math
from dataclasses import dataclass

import torch

from constrained_trace_ebm.arms import (
    CEM_ELITES,
    CEM_POPULATION,
    _refit_categoricals,
    _RepairPolicy,
    _sample_population,
)
from constrained_trace_ebm.monitors import compile_monitor
from constrained_trace_ebm.optim import B_EDIT, _hard_objective, _relax, random_repair


@dataclass(frozen=True)
class Sampled:
    events: tuple
    objective: float
    feu_spent: int


def random_sampler(spec, a0, rng, budget):
    return random_repair(spec, a0, rng, budget=budget)


def cem_sampler(spec, a0, rng, budget):
    """The rng seeds both the start draw (as arms.py's random.Random(seed)) and the
    torch generator of the population draws (one 63-bit draw), so the run replays."""
    a0 = tuple(a0)
    monitor = compile_monitor(spec)
    policy = _RepairPolicy(start=a0, r=B_EDIT, start_logits=_relax(a0))
    gen = torch.Generator().manual_seed(rng.getrandbits(63))
    categoricals = policy.init_categoricals(rng)
    best, best_score, spent = None, math.inf, 0
    # shortcut: below 30 FEU one iteration overspends (journal: never on dev, T >= 14)
    for _ in range(max(1, budget // CEM_POPULATION)):
        population = [policy.project_candidate(c, categoricals) for c in _sample_population(categoricals, gen)]
        scores = []
        for candidate in population:
            score = _hard_objective(spec, candidate, monitor)
            spent += 1
            scores.append(score)
            if best is None or score < best_score:
                best, best_score = candidate, score
        elite = sorted(range(CEM_POPULATION), key=lambda i: (scores[i], i))[:CEM_ELITES]
        categoricals = _refit_categoricals(categoricals, [population[i] for i in elite])
    return Sampled(best, best_score, spent)

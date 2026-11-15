"""The Rock 5 gradient arm with its five construction choices as switches (arms G0-G6; test T11).

A copy of `optim.gradient_repair` (renorm "bounded", the binding reading);
`optim.py` stays frozen. With every switch off it returns exactly
`gradient_repair`'s outcome for the same `random.Random` (G0).

    start_at_a0     G1: start from the relaxed a0 instead of a prior draw (the rng is unused)
    check_iterates  G2: snap and judge every scored iterate (oracle, +1 FEU each),
                    return the first valid one
    anneal          G3: temperature from 1 down to 0.1 (geometric) instead of a fixed 0.5
    reset_adam      G4: Adam state cleared after each projection
    radius          G5: edit radius 4 instead of 3 (prior draw, projection, snap)
"""

import math

import torch

from constrained_trace_ebm import oracle
from constrained_trace_ebm.fsm import Trace
from constrained_trace_ebm.monitors import compile_monitor
from constrained_trace_ebm.optim import (
    ADAM_BETAS,
    ADAM_LR,
    B_EDIT,
    FEU_BUDGET,
    TAU,
    SearchOutcome,
    _draw_from_prior,
    _hamming,
    _hard_objective,
    _radius_project,
    _relax,
    _snap,
)
from constrained_trace_ebm.soft import log_satisfaction
from constrained_trace_ebm.validate import ValidationError

ARMS = {
    "G0": {},
    "G1": {"start_at_a0": True},
    "G2": {"check_iterates": True},
    "G3": {"anneal": True},
    "G4": {"reset_adam": True},
    "G5": {"radius": 4},
}
ARMS["G6"] = {k: v for g in ("G1", "G2", "G3", "G4", "G5") for k, v in ARMS[g].items()}

TAU_START, TAU_END = 1.0, 0.1


def _tau(k, steps, anneal):
    if not anneal:
        return TAU
    return TAU_START * (TAU_END / TAU_START) ** (k / max(1, steps - 1))


def repair(spec, a0, rng, *, start_at_a0=False, check_iterates=False, anneal=False, reset_adam=False,
           radius=B_EDIT, budget=FEU_BUDGET):
    a0, r = tuple(a0), radius
    if r > len(a0):
        raise ValidationError(f"radius r={r} exceeds trace length {len(a0)}")
    if budget % 3 != 0:
        raise ValidationError(f"gradient budget must be a multiple of 3 (forward=1, backward=2), got {budget}")
    monitor = compile_monitor(spec)

    candidate0 = a0 if start_at_a0 else _draw_from_prior(a0, r, rng)
    start_logits = _relax(a0)
    z0 = _relax(candidate0)
    initial_objective = (-log_satisfaction(spec, z0, monitor)).item()
    if not math.isfinite(initial_objective):
        return SearchOutcome(
            events=a0, objective=float("inf"), feu_spent=0, hamming_from_start=0, nonfinite_evals=1,
            steps_improved=0, initial_objective=initial_objective, best_soft_objective=initial_objective,
        )

    steps = budget // 3
    z = z0.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=ADAM_LR, betas=ADAM_BETAS)

    best_score = initial_objective
    best_snapshot = z.detach().clone()
    steps_improved = nonfinite_evals = feu_spent = 0

    def outcome(events):
        return SearchOutcome(
            events=events, objective=_hard_objective(spec, events, monitor), feu_spent=feu_spent,
            hamming_from_start=_hamming(events, a0), nonfinite_evals=nonfinite_evals,
            steps_improved=steps_improved, initial_objective=initial_objective, best_soft_objective=best_score,
        )

    for k in range(steps):
        if check_iterates:
            events = _snap(z.detach(), a0, r)
            feu_spent += 1  # one exact judgement
            if oracle.check(spec, Trace(events=events)).valid:
                return outcome(events)

        loss = -log_satisfaction(spec, z / _tau(k, steps, anneal), monitor)
        score = loss.item()
        feu_spent += 3  # forward (1) + backward (2), charged regardless of the score

        if not math.isfinite(score):
            nonfinite_evals += 1
        elif score < best_score:
            best_score = score
            best_snapshot = z.detach().clone()
            steps_improved += 1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            z.copy_(torch.log_softmax(z, dim=-1))
            z.copy_(_radius_project(z, start_logits, a0, r))
        if reset_adam:
            optimizer.state.clear()

    return outcome(_snap(best_snapshot, a0, r))

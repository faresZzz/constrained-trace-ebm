"""§6.2's frozen search arms for `task = repair` (PROTOCOL.md §6.1, §6.2).

Two arms share one search space and one objective, so that a later claim
"gradient beats random" is about landscape quality and not about a fairness gap
smuggled into the setup. Four things make that comparison honest, and each is a
place a plausible shortcut would have been wrong:

1. **The search space is the Hamming ball `H(a0, r)`, not additive noise on
   one-hot logits.** PROTOCOL.md §6.2 calls the noise construction a "decisive
   protocol error": additive noise leaves the original coordinate strictly
   largest almost surely, so random search would snap back to `a0` every time
   and gradient would appear to win for a reason unrelated to the landscape.
   The discrete prior `pi(a0, r)` here draws a count, then positions, then
   replacement symbols, and every draw is checked (`tests/test_optim.py`) to
   land inside the ball and differ from `a0`.
2. **The relaxation is finite everywhere.** `_relax` puts the favoured symbol
   at `+RELAX_M` and everything else at `0` -- unlike `soft.hard_logits`'s
   `0`/`-inf` vertex encoding, which would freeze every non-favoured event's
   probability at exactly zero and make the interior of the simplex
   unreachable by gradient.
3. **The upfront `-inf` guard is probed with finite logits, never with `a0`'s
   own hard encoding.** `a0` is *always* oracle-invalid by the calling
   contract, so `log_satisfaction(spec, hard_logits(a0))` is `-inf`
   unconditionally and would fire on every call, telling a caller nothing.
   `log_satisfaction` is `-inf` exactly when no accepting `(fsm_state,
   monitor_state)` pair is reachable in exactly `horizon` steps -- a
   structural property of `(spec, horizon)` alone that does not depend on
   *which* logits are fed in, as long as they are finite (finite logits give
   every event strictly positive probability everywhere, so the DP that
   `log_satisfaction` runs sees the same graph regardless of the specific
   values). Probing with the relaxation of one `pi(a0, r)` draw therefore
   answers "is this instance searchable at all", and the same draw is then
   reused as the optimiser's starting iterate (gradient arm) or as the first
   scored candidate (random arm) -- no budget is spent on the check.
4. **`oracle.check` (L1) never appears in this module.** Selection inside both
   arms is by L2's `-log_satisfaction` alone; a caller wanting a final,
   oracle-confirmed verdict evaluates `SearchOutcome.events` itself, after the
   search has already committed to its answer. Importing `oracle` here would
   make that boundary unenforceable by inspection.

**Budget (PROTOCOL.md §6.1).** Forward-equivalent units: forward = 1,
backward = 2, so one gradient step costs 3 and one discrete-candidate
evaluation costs 1. Both arms spend exactly `FEU_BUDGET = 300`: the gradient
arm as `FEU_BUDGET // 3 = 100` Adam steps, the random arm as `FEU_BUDGET`
i.i.d. draws. The one-off finiteness probe before the loop is deliberately
*not* charged to either count -- PROTOCOL.md's own instruction is to avoid
"silently running 100 dead steps" when the instance is infeasible, so the
probe has to be cheaper than the thing it is guarding.

**The renormalisation ambiguity: measured, then resolved.** PROTOCOL.md §6.2
froze the gradient arm's per-step update as "the iterate is renormalised by
softmax at `tau = 0.5`", which admits two non-equivalent readings:

- `renorm="sharpening"` -- the more literal reading: `z <- log_softmax(z / tau)`
  applied to the iterate itself, every step. `log_softmax` is idempotent on
  log-probabilities, so this *compounds*: each step doubles the logit gaps
  before renormalising.
- `renorm="bounded"` (**default, and binding**): the iterate is kept a plain
  log-probability via `z <- log_softmax(z)` (no `tau`), and `tau` is applied
  where §5 applies it -- when the objective is *evaluated*, i.e. the loss is
  `-log_satisfaction(spec, z / tau)`. This does not compound.

`sharpening` is **degenerate, by arithmetic**: from the relaxed prior's gap of
`RELAX_M = 3.0`, doubling gives `6 -> 12 -> 24 -> 48`, and in float64 the softmax
is *exactly* one-hot -- `1 - p_max` underflows to `0.0` -- by step 4 of 100.
Adam's additive `lr = 0.1` cannot counteract a geometric doubling, so the arm
spends its full 300 FEU without moving, raising nothing, producing no `NaN`, and
evaluating no non-finite objective. Measured on the R3.0b pilot over 96 runs per
arm: 1/96 oracle-verified repairs and 0.2 improving steps out of 100, against
84/96 and 78.7 for `bounded` (`results/pilot_l2.json`; PROTOCOL.md §6.2,
"Renormalisation, disambiguated").

`sharpening` is kept rather than deleted so that the pilot's comparison stays
reproducible from the shipped code. It is not a supported mode: no claim may be
measured under it.

**The projection's two spaces are not a bug.** Per-position deviation is read
from `softmax(z_t)` (a probability, used only to *rank* positions), while the
positions that lose the ranking are reset by writing `a0`'s relaxed **logits**
back (PROTOCOL.md §6.2's explicit note). Making the two consistent -- e.g.
resetting probabilities, or ranking on logits -- was pre-empted by the frozen
text and is not "fixed" here.

**Common to both arms** (PROTOCOL.md §6.2): identical start `a0`; horizon
fixed to `len(a0)`; stopping only at budget exhaustion, never early; iterate
selection is the *best*-scoring candidate seen, never the last; no restarts.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from constrained_trace_ebm.fsm import EVENTS, Spec
from constrained_trace_ebm.monitors import ProductMonitor, compile_monitor
from constrained_trace_ebm.soft import hard_logits, log_satisfaction
from constrained_trace_ebm.validate import ValidationError

_EVENT_INDEX = {event: i for i, event in enumerate(EVENTS)}
_DTYPE = torch.float64

B_EDIT = 3
"""The Hamming-ball radius `r` (PROTOCOL.md §6.2): every arm's search space is
`H(a0, B_EDIT)`, and every arm's final candidate is checked to lie inside it."""

FEU_BUDGET = 300
"""Forward-equivalent units per instance, per arm (PROTOCOL.md §6.1)."""

RELAX_M = 3.0
"""Logit margin of the favoured symbol in the interior relaxation (PROTOCOL.md
§6.2): finite (unlike `soft.hard_logits`), large enough that `argmax` recovers
the discrete candidate exactly (see `tests/test_optim.py`)."""

TAU = 0.5
"""Softmax temperature for the gradient arm's per-step renormalisation
(PROTOCOL.md §6.2)."""

ADAM_LR = 0.1
ADAM_BETAS: tuple[float, float] = (0.9, 0.999)
"""Adam hyperparameters, frozen by PROTOCOL.md §6.2."""

GRADIENT_STEPS = FEU_BUDGET // 3
"""100 at the default budget -- PROTOCOL.md §6.1's frozen table entry
"gradient | 100 steps | 300"."""


@dataclass(frozen=True)
class SearchOutcome:
    """One arm's result on one repair instance.

    `steps_improved` and `best_soft_objective` are meaningful only for the
    gradient arm (random search has no notion of a "step"); `random_repair`
    reports `steps_improved=0` and mirrors `initial_objective` into
    `best_soft_objective`; there is no distinct soft running-best to report.
    """

    events: tuple[str, ...]
    objective: float
    feu_spent: int
    hamming_from_start: int
    nonfinite_evals: int
    steps_improved: int
    initial_objective: float
    best_soft_objective: float


def _hamming(a: Sequence[str], b: Sequence[str]) -> int:
    return sum(x != y for x, y in zip(a, b))


def _draw_from_prior(a0: Sequence[str], r: int, rng: random.Random) -> tuple[str, ...]:
    """One draw from `pi(a0, r)` (PROTOCOL.md §6.2): `d ~ Uniform{1..r}`, then
    `d` positions uniformly without replacement, then for each an event chosen
    uniformly over `EVENTS \\ {a0[t]}`. Every draw lies in the ball and differs
    from `a0` at every chosen position -- never equal to `a0`, since `d >= 1`.
    """
    d = rng.randint(1, r)
    positions = rng.sample(range(len(a0)), d)
    candidate = list(a0)
    for t in positions:
        candidate[t] = rng.choice([event for event in EVENTS if event != a0[t]])
    return tuple(candidate)


def _relax(candidate: Sequence[str]) -> torch.Tensor:
    """Interior relaxation of a discrete candidate (PROTOCOL.md §6.2): the
    favoured symbol at each position sits at `+RELAX_M`, everything else at
    `0` -- finite, so gradients can move probability mass off it."""
    z = torch.zeros((len(candidate), len(EVENTS)), dtype=_DTYPE)
    for t, event in enumerate(candidate):
        z[t, _EVENT_INDEX[event]] = RELAX_M
    return z


def _radius_project(z: torch.Tensor, start_logits: torch.Tensor, a0: Sequence[str], r: int) -> torch.Tensor:
    """Radius projection (PROTOCOL.md §6.2): the `r` positions with the largest
    deviation from `a0` stay free; every other position is reset to
    `start_logits` (`a0`'s own relaxation). Deviation is read from
    `softmax(z_t)`, a probability; the reset writes back `start_logits`, i.e.
    logits -- reading probabilities and writing logits is the frozen text's
    explicit intent, not an inconsistency to remove.
    """
    with torch.no_grad():
        a0_index = torch.tensor([_EVENT_INDEX[event] for event in a0], dtype=torch.long)
        probs = torch.softmax(z, dim=-1)
        deviation = 1.0 - probs.gather(1, a0_index.unsqueeze(1)).squeeze(1)
        free = torch.topk(deviation, k=r).indices
        keep = torch.zeros(len(a0), dtype=torch.bool)
        keep[free] = True
        return torch.where(keep.unsqueeze(1), z, start_logits)


def _snap(z: torch.Tensor, a0: Sequence[str], r: int) -> tuple[str, ...]:
    """Final discretisation (PROTOCOL.md §6.2): `argmax` each position (ties
    broken toward the lowest event index, `torch.argmax`'s own convention,
    matching PROTOCOL.md §5). If more than `r` positions then differ from
    `a0`, the smallest-deviation excess positions revert to `a0` until exactly
    `r` (or fewer) remain -- a standalone guarantee, not one that assumes `z`
    already went through `_radius_project`.
    """
    with torch.no_grad():
        candidate = [EVENTS[i] for i in torch.argmax(z, dim=-1).tolist()]
        diffs = [t for t in range(len(a0)) if candidate[t] != a0[t]]
        if len(diffs) > r:
            probs = torch.softmax(z, dim=-1)
            by_deviation = sorted(diffs, key=lambda t: (1.0 - probs[t, _EVENT_INDEX[a0[t]]]).item())
            for t in by_deviation[: len(diffs) - r]:
                candidate[t] = a0[t]
    return tuple(candidate)


def _hard_objective(spec: Spec, candidate: Sequence[str], monitor: ProductMonitor) -> float:
    """L2's `-log P` of a fully discrete candidate: exactly `0.0` if `candidate`
    is oracle-valid, exactly `+inf` if not (the vertex-equality property
    `soft.py` is proven to have)."""
    return (-log_satisfaction(spec, hard_logits(candidate), monitor)).item()


def random_repair(
    spec: Spec, a0: Sequence[str], rng: random.Random, *, r: int = B_EDIT, budget: int = FEU_BUDGET
) -> SearchOutcome:
    """The random arm (PROTOCOL.md §6.2): `budget` i.i.d. draws from
    `pi(a0, r)`, each a discrete candidate scored by L2's exact hard-vertex
    energy (`_hard_objective`) -- never by `oracle.check`. The best-scoring
    draw is returned; ties keep the first draw seen, so the outcome is a
    deterministic function of `rng`'s seed.
    """
    a0 = tuple(a0)
    if r > len(a0):
        raise ValidationError(f"radius r={r} exceeds trace length {len(a0)}")
    monitor = compile_monitor(spec)

    candidate0 = _draw_from_prior(a0, r, rng)
    initial_objective = (-log_satisfaction(spec, _relax(candidate0), monitor)).item()
    if not math.isfinite(initial_objective):
        return SearchOutcome(
            events=a0,
            objective=float("inf"),
            feu_spent=0,
            hamming_from_start=0,
            nonfinite_evals=1,
            steps_improved=0,
            initial_objective=initial_objective,
            best_soft_objective=initial_objective,
        )

    best_score = float("inf")
    best_candidate = candidate0
    feu_spent = 0
    candidate = candidate0
    for i in range(budget):
        if i > 0:
            candidate = _draw_from_prior(a0, r, rng)
        score = _hard_objective(spec, candidate, monitor)
        feu_spent += 1
        if score < best_score:
            best_score = score
            best_candidate = candidate

    return SearchOutcome(
        events=best_candidate,
        objective=best_score,
        feu_spent=feu_spent,
        hamming_from_start=_hamming(best_candidate, a0),
        nonfinite_evals=0,
        steps_improved=0,
        initial_objective=initial_objective,
        best_soft_objective=initial_objective,
    )


def gradient_repair(
    spec: Spec,
    a0: Sequence[str],
    rng: random.Random,
    *,
    r: int = B_EDIT,
    budget: int = FEU_BUDGET,
    renorm: Literal["sharpening", "bounded"] = "bounded",
) -> SearchOutcome:
    """The gradient arm (PROTOCOL.md §6.2): Adam on event logits initialised at
    one relaxed `pi(a0, r)` draw, radius-projected every step, argmax-snapped
    at the end.

    `renorm` selects between the two readings of "renormalised by softmax at
    tau=0.5" documented in the module docstring. `"bounded"` is binding
    (PROTOCOL.md §6.2, "Renormalisation, disambiguated"); `"sharpening"` is
    retained only so the R3.0b pilot that measured it degenerate stays
    reproducible, and no claim may be measured under it.

    Stops only at budget exhaustion (`budget // 3` steps, no early stop);
    returns the best-scoring iterate seen across all steps, not the last.
    """
    a0 = tuple(a0)
    if r > len(a0):
        raise ValidationError(f"radius r={r} exceeds trace length {len(a0)}")
    if budget % 3 != 0:
        raise ValidationError(f"gradient budget must be a multiple of 3 (forward=1, backward=2), got {budget}")
    if renorm not in ("sharpening", "bounded"):
        raise ValidationError(f"unknown renorm mode {renorm!r}")
    monitor = compile_monitor(spec)

    candidate0 = _draw_from_prior(a0, r, rng)
    start_logits = _relax(a0)
    z0 = _relax(candidate0)
    initial_objective = (-log_satisfaction(spec, z0, monitor)).item()
    if not math.isfinite(initial_objective):
        return SearchOutcome(
            events=a0,
            objective=float("inf"),
            feu_spent=0,
            hamming_from_start=0,
            nonfinite_evals=1,
            steps_improved=0,
            initial_objective=initial_objective,
            best_soft_objective=initial_objective,
        )

    steps = budget // 3
    z = z0.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([z], lr=ADAM_LR, betas=ADAM_BETAS)

    best_score = initial_objective
    best_snapshot = z.detach().clone()
    steps_improved = 0
    nonfinite_evals = 0
    feu_spent = 0

    for _ in range(steps):
        scored_logits = z if renorm == "sharpening" else z / TAU
        loss = -log_satisfaction(spec, scored_logits, monitor)
        score = loss.item()
        feu_spent += 3  # forward (1) + backward (2), charged regardless of the score

        if not math.isfinite(score):
            # Never clamp or epsilon-shift: report the hazard and keep the last
            # known-good snapshot, exactly as recorded so far.
            nonfinite_evals += 1
        elif score < best_score:
            best_score = score
            best_snapshot = z.detach().clone()
            steps_improved += 1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            if renorm == "sharpening":
                z.copy_(torch.log_softmax(z / TAU, dim=-1))
            else:
                z.copy_(torch.log_softmax(z, dim=-1))
            z.copy_(_radius_project(z, start_logits, a0, r))

    snapped = _snap(best_snapshot, a0, r)
    return SearchOutcome(
        events=snapped,
        objective=_hard_objective(spec, snapped, monitor),
        feu_spent=feu_spent,
        hamming_from_start=_hamming(snapped, a0),
        nonfinite_evals=nonfinite_evals,
        steps_improved=steps_improved,
        initial_objective=initial_objective,
        best_soft_objective=best_score,
    )

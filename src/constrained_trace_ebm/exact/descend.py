"""Instrumented, model-free solvers for milestone 2, statements 1--5.

Round indices are zero based, including terminal valley rounds. Evaluation
counts charge the energy only; exact diagnostic passes and judges are free.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch

from constrained_trace_ebm.exact import dp, rounding


@dataclass(frozen=True)
class Round:
    choice: tuple[int, int]
    neighbour_class: str
    live: bool
    end: str


@dataclass(frozen=True)
class Descent:
    path: list
    outcome: str
    d0: int
    optimal_success: bool
    success: bool
    first_dead_end: int | None
    dead_end_count: int
    valley_count: int
    live_rounds: int
    evaluations: int
    rounds: tuple[Round, ...]


def _distance(A, a):
    d, _ = dp.dopt(A, a)
    if d is None:
        raise ValueError("Sat must be nonempty")
    return d


def _preferred(table_fn, A, a):
    table = np.asarray(table_fn(a), dtype=np.float64)
    if table.shape != (A.T, len(A.alphabet)) or not np.isfinite(table).all():
        raise ValueError("energy table must be finite and have shape [T, alphabet size]")
    here = table[0, A.index[a[0]]]
    value, t, x = min((table[t, x], t, x) for t in range(A.T)
                      for x, e in enumerate(A.alphabet) if e != a[t])
    return t, x, value >= here


def _class(d, changed):
    return {-1: "useful", 0: "neutral", 1: "harmful"}[int(changed - d)]


def descend(table_fn, A, a0, R=None):
    """Solver D; the path includes a0, but a valley adds no trace to it.

    Success at d0 is inferred from the single run (corollary 2), provided
    this run reaches that budget. A smaller R cannot establish later success.
    """
    a = tuple(a0)
    if len(a) != A.T or A.T == 0 or len(A.alphabet) < 2:
        raise ValueError("expected a nonempty trace and at least two events")
    R = A.T if R is None else R
    if not isinstance(R, int) or R < 0:
        raise ValueError("R must be a nonnegative integer")
    d0 = _distance(A, a)
    path, rounds = [a], []
    first, dead, valleys, live_count = None, 0, 0, 0
    outcome = "out_of_steps"
    for j in range(R):
        if A.accepts(a):
            outcome = "valid"
            break
        distances = dp.dopt_table(A, a)
        d = distances[0, A.index[a[0]]]
        live = bool(d <= R - j)
        t, x, valley = _preferred(table_fn, A, a)
        kind = _class(d, distances[t, x])
        end = "valley" if valley else ("keep-alive" if distances[t, x] <= R - j - 1 else "dead end")
        if live:
            live_count += 1
            if valley:
                valleys += 1
            elif end == "dead end":
                dead += 1
                first = j
        rounds.append(Round((t, x), kind, live, end))
        if valley:
            outcome = "valley"
            break
        a = a[:t] + (A.alphabet[x],) + a[t + 1:]
        path.append(a)
    if A.accepts(a):
        outcome = "valid"
    success = outcome == "valid"
    return Descent(path, outcome, d0, success and len(path) - 1 <= d0, success,
                   first, dead, valleys, live_count,
                   1 + A.T * (len(A.alphabet) - 1) * len(rounds), tuple(rounds))


def exact_table(A):
    """The exact Hamming repair distance at every replacement."""
    return lambda a: dp.dopt_table(A, a)


def judge_table(A):
    """Statement 4's perfect complete-trace judge, E* = 1[invalid]."""
    return lambda a: np.array([[float(not A.accepts(tuple(a[:t]) + (e,) + tuple(a[t + 1:])))
                               for e in A.alphabet] for t in range(A.T)], dtype=np.float64)


def random_success_probability(A, a0):
    """Statement 3: success in exactly d0 uniform single-neighbour draws."""
    d, count = dp.dopt(A, a0)
    if d is None:
        raise ValueError("Sat must be nonempty")
    return math.factorial(d) * count / (A.T * (len(A.alphabet) - 1)) ** d


def random_descent(A, a0, rng):
    """Uniform neighbours, no valley test, judge stop, budget d0.

    Accepts a Python random.Random generator and returns a solver path.
    """
    a = tuple(a0)
    d = _distance(A, a)
    path = [a]
    for _ in range(d):
        if A.accepts(a):
            break
        t, x = divmod(rng.randrange(A.T * (len(A.alphabet) - 1)), len(A.alphabet) - 1)
        x += x >= A.index[a[t]]
        a = a[:t] + (A.alphabet[x],) + a[t + 1:]
        path.append(a)
    return path


def exact_path_rates(table_fn, A, a0):
    """Definition 3, with valley a separate, non-useful category."""
    path = descend(exact_table(A), A, a0).path
    counts = dict.fromkeys(("useful", "neutral", "harmful", "valley"), 0)
    for a in path[:-1]:
        t, x, valley = _preferred(table_fn, A, a)
        table = dp.dopt_table(A, a)
        counts["valley" if valley else _class(table[0, A.index[a[0]]], table[t, x])] += 1
    n = len(path) - 1
    return {**counts, "dead_end_rate": (n - counts["useful"]) / n if n else None}


@dataclass(frozen=True)
class GradientRounded:
    events: tuple
    success: bool
    optimal_success: bool
    d_history: tuple
    first_optimality_dead_end: int | None
    first_validity_dead_end: int | None
    evaluations: int


def round_grad(energy_q, A, a0, beta):
    """Solver B, differentiating the given extension to positive arrays.

    Fixed prefixes are one-hot boundary values. The energy must support these
    boundaries with a finite gradient whenever a valid completion exists.
    """
    a0 = tuple(a0)
    keep = A.labels(a0)
    base = torch.tensor(np.exp(rounding._centred(A, a0, beta)), dtype=torch.float64)
    backward = dp._min_passes(A, dp._mismatch(A, a0))[2]
    if not np.isfinite(backward[0, A.initial]):
        raise ValueError("Sat must be nonempty")
    state, mismatch, events = A.initial, 0, []
    history = [float(backward[0, state])]
    opt_dead = valid_dead = None
    for t in range(A.T):
        q = base.clone().requires_grad_(True)
        energy = energy_q(q)
        if energy.numel() != 1:
            raise ValueError("energy_q must return a scalar")
        gradient, = torch.autograd.grad(energy, q, grad_outputs=torch.ones_like(energy))
        score = (-q[t] * gradient[t]).detach().numpy()
        if not np.isfinite(score).all():
            raise ValueError("energy_q returned a nonfinite score")
        # Relative equality also makes sense for negative hand-energy scores.
        tied = np.flatnonzero(score >= score.max() - rounding._TIE * abs(score.max()))
        x = int(keep[t]) if keep[t] in tied else int(tied[0])
        mismatch += x != keep[t]
        state = A.delta[t, state, x]
        D = float(mismatch + backward[t + 1, state])
        if opt_dead is None and D > history[-1]:
            opt_dead = t
        if valid_dead is None and math.isinf(D):
            valid_dead = t
        history.append(D)
        events.append(A.alphabet[x])
        base[t] = 0
        base[t, x] = 1
    success = A.accepts(events)
    return GradientRounded(tuple(events), success, success and history[-1] == history[0],
                           tuple(history), opt_dead, valid_dead, 3 * A.T)


def neg_log_p_torch(A):
    """-log P(q), without row normalization, using a torch log-semiring pass.

    Work backward only over states with an accepting suffix. Mask zero q
    before log so one-hot prefixes have finite, correct partial derivatives.
    """
    def energy(q):
        if q.dtype != torch.float64 or q.device.type != "cpu":
            raise ValueError("expected CPU float64 q")
        positive = q > 0
        log_q = torch.where(positive, torch.log(torch.where(positive, q, torch.ones_like(q))), -torch.inf)
        value = torch.where(torch.as_tensor(A.accepting), 0.0, -torch.inf).to(q.dtype)
        for t in range(A.T - 1, -1, -1):
            terms = value[torch.as_tensor(A.delta[t].copy())] + log_q[t][None, :]
            live = torch.isfinite(terms).any(dim=1)
            safe = torch.where(live[:, None], terms, torch.zeros_like(terms))
            value = torch.where(live, torch.logsumexp(safe, dim=1), -torch.inf)
        return -value[A.initial]

    return energy


def j_rep(solver_runs):
    """Joint optimal repair share, separately for trigger and response swaps.

    Rows carry `field`, `optimal_s`, `optimal_swapped`; empty groups give None.
    """
    out = {}
    rows = list(solver_runs)
    for field in ("trigger", "response"):
        group = [r for r in rows if r["field"] == field]
        out[field] = (sum(bool(r["optimal_s"]) and bool(r["optimal_swapped"]) for r in group)
                      / len(group)) if group else None
    return out

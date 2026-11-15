"""Simultaneous update U(q): every position set to its posterior at once (arms U0-U2; test T9).

    start(a0, alphabet, beta=6.0, noise=0.0, rng=None)
                        fuzzy trace centred on a0 (logit beta on the event taken),
                        plus seeded Gaussian noise of std `noise` (U0: 0, U1: 0.1, U2: 1)
    step(A, z)          logits of U(q), mu_t = posterior (theorem 8.2); -inf where mu_t(x) = 0
    descend(A, z0, max_iter=200)
                        iterate until the gain in log P falls below 1e-12;
                        outcome "success" (P > 1 - 1e-9), "saddle" (P < 0.99), else "slow"
"""

from dataclasses import dataclass

import numpy as np

from constrained_trace_ebm.exact import dp


@dataclass(frozen=True)
class Descent:
    outcome: str
    p_final: float
    iterations: int
    events: tuple  # argmax of the final law
    feu: int  # 3 per iteration


def start(a0, alphabet, beta=6.0, noise=0.0, rng=None):
    alphabet = tuple(alphabet)
    z = beta * (np.arange(len(alphabet))[None, :] == np.array([alphabet.index(e) for e in a0])[:, None])
    return z + rng.normal(size=z.shape) * noise if noise else z.astype(float)


def step(A, z):
    with np.errstate(divide="ignore"):
        return np.log(dp.posterior(A, z))


def descend(A, z0, max_iter=200):
    z = np.asarray(z0, dtype=float)
    lp, it = dp.log_prob_sat(A, z), 0
    while it < max_iter:
        z_next = step(A, z)
        lp_next = dp.log_prob_sat(A, z_next)
        it += 1
        gain, z, lp = lp_next - lp, z_next, lp_next
        if gain < 1e-12:
            break
    p = float(np.exp(lp))
    outcome = "success" if p > 1 - 1e-9 else ("saddle" if p < 0.99 else "slow")
    events = tuple(A.alphabet[int(np.argmax(row))] for row in z)
    return Descent(outcome, p, it, events, 3 * it)

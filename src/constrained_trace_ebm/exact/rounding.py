"""Sequential rounding, positions fixed left to right (protocol task 5; tests T4, T10, T13).

    round_mu(A, a0, beta)    R1 (R1* with beta = beta_star(A)): argmax q_t(x) P(Sat | a_t = x)
    round_p(A, a0, beta)     R2: argmax P(Sat | a_t = x)
    round_counter(A, a0, r)  R3 / R4: rule P on dp.counter(A, a0, r) from the uniform law
    beta_star(A)             log |Sat_T| + 1 (theorem 4.4 ii)

Once positions < t are fixed, the forward law sits on the single state their
prefix reaches, so P(Sat | a_t = x) is the backward value of the original law
at t + 1 in delta_t(state, x): one backward pass serves every round.
"""

from dataclasses import dataclass

import numpy as np

from constrained_trace_ebm.exact import dp

# Ties (equal up to last-bit noise) keep a0's event when it is tied, else the smallest index
# (author, 16/11: do not change what need not change).
_TIE = 1e-12


@dataclass(frozen=True)
class Rounded:
    events: tuple
    feu: int  # 3 per round, times the automaton's size factor
    p_history: tuple  # P_q(Sat) before the first round and after each round
    first_dead_end: int | None  # first round whose choice makes P zero from a live state


def _round(A, log_q, rule, a0, size_factor=1):
    beta = dp._log_passes(A, log_q)[1]
    keep = A.labels(a0)
    state, events, dead = A.initial, [], None
    hist = [np.exp(beta[0, state])]
    for t in range(A.T):
        cond = np.exp(beta[t + 1][A.delta[t, state]])  # P(Sat | prefix, a_t = x)
        score = np.exp(log_q[t]) * cond if rule == "mu" else cond
        tied = np.flatnonzero(score >= score.max() * (1 - _TIE))
        x = int(keep[t]) if keep[t] in tied else int(tied[0])
        if dead is None and hist[-1] > 0 and cond[x] == 0:
            dead = t
        state = A.delta[t, state, x]
        events.append(A.alphabet[x])
        hist.append(cond[x])
    return Rounded(tuple(events), 3 * A.T * size_factor, tuple(hist), dead)


def _centred(A, a0, beta):
    return dp._log_q(beta * (np.arange(len(A.alphabet))[None, :] == A.labels(a0)[:, None]))


def round_mu(A, a0, beta=6.0):
    return _round(A, _centred(A, a0, beta), "mu", a0)


def round_p(A, a0, beta=6.0):
    return _round(A, _centred(A, a0, beta), "p", a0)


def round_counter(A, a0, r):
    uniform = np.full((A.T, len(A.alphabet)), -np.log(len(A.alphabet)))
    return _round(dp.counter(A, a0, r), uniform, "p", a0, size_factor=r + 2)


def beta_star(A):
    return dp.log_sat_size(A) + 1.0

"""Exact dynamic programs over a deterministic automaton (protocol task 4; tests T1-T3, T5, T6).

Every quantity of milestone 0 is a forward/backward pass over one automaton,
in one of two semirings:

* the log semiring (logsumexp, +) with a per-step label weight W[t, y]:
  log P_q(Sat) (W = log q), log |Sat_T| (W = 0), E_beta (W = -beta [y != a_t]);
* the (min, count) semiring with cost [y != a_t]: (d_opt, N_opt).

A position-t table ("a with a_t replaced by x") needs no extra pass: with the
forward value at t and the backward value at t + 1, the step-t label is the
only free term (theorem 3.2 of milestone -1).

An automaton carries a time-indexed total transition table delta[t, q, y]
(the counter of theorem 4.3 depends on t); missing transitions go to a sink
that never accepts. The trie of `from_traces` and the product FSM x monitor of
`from_spec` are time-invariant and stored broadcast.
"""

import numpy as np

from constrained_trace_ebm.fsm import EVENTS
from constrained_trace_ebm.monitors import REJECT, compile_monitor
from constrained_trace_ebm.soft import _transition_tables


class Automaton:
    """delta: int array [T, n, |alphabet|]; accepting: bool array [n]."""

    def __init__(self, alphabet, T, delta, initial, accepting):
        self.alphabet, self.T = tuple(alphabet), T
        self.delta, self.initial, self.accepting = delta, initial, np.asarray(accepting, dtype=bool)
        self.index = {e: i for i, e in enumerate(self.alphabet)}

    @property
    def n(self):
        return self.delta.shape[1]

    def accepts(self, a):
        if len(a) != self.T:
            return False
        q = self.initial
        for t, e in enumerate(a):
            q = self.delta[t, q, self.index[e]]
        return bool(self.accepting[q])

    def labels(self, a):
        return np.array([self.index[e] for e in a])


def _static(table, T):
    return np.broadcast_to(np.asarray(table, dtype=np.int64), (T, *np.shape(table)))


def from_traces(sat, alphabet):
    """A trie accepting exactly `sat` (state 1 is the sink)."""
    alphabet, T = tuple(alphabet), len(sat[0])
    index = {e: i for i, e in enumerate(alphabet)}
    rows, leaves = [[1] * len(alphabet), [1] * len(alphabet)], set()
    for a in sat:
        q = 0
        for e in a:
            if rows[q][index[e]] == 1:
                rows.append([1] * len(alphabet))
                rows[q][index[e]] = len(rows) - 1
            q = rows[q][index[e]]
        leaves.add(q)
    accepting = np.zeros(len(rows), dtype=bool)
    accepting[list(leaves)] = True
    return Automaton(alphabet, T, _static(rows, T), 0, accepting)


def from_spec(spec, T):
    """Product FSM x monitor (definition 1.2), soft.py's tables: state s * M + m,
    sink row s = fsm.n_states absorbing, acceptance = not sink and m != REJECT."""
    monitor = compile_monitor(spec)
    index, n_s, n_m = _transition_tables(spec, monitor)  # [a, s, m] -> s' * M + m'
    delta = index.numpy().reshape(len(EVENTS), n_s * n_m).T
    accepting = np.ones((n_s, n_m), dtype=bool)
    accepting[spec.fsm.n_states, :] = False
    accepting[:, REJECT] = False
    return Automaton(EVENTS, T, _static(delta, T), spec.fsm.initial * n_m + monitor.initial, accepting.ravel())


def counter(A, a0, r):
    """Theorem 4.3: A x (Hamming count to a0, capped at r); the last state is a sink."""
    a0, k = A.labels(a0), len(A.alphabet)
    sink = A.n * (r + 1)
    q = np.arange(A.n)[:, None, None]
    c = np.arange(r + 1)[None, :, None]
    delta = np.empty((A.T, sink + 1, k), dtype=np.int64)
    for t in range(A.T):
        c_next = c + (np.arange(k)[None, None, :] != a0[t])
        to = A.delta[t][q[:, :, 0], :] * (r + 1) + c_next  # [n, r+1, k]
        delta[t, :sink] = np.where(c_next <= r, to, sink).reshape(sink, k)
        delta[t, sink] = sink
    accepting = np.append(np.repeat(A.accepting, r + 1), False)
    return Automaton(A.alphabet, A.T, delta, A.initial * (r + 1), accepting)


# ------------------------------------------------------------------ log semiring


def _log_passes(A, W):
    """Forward alpha[t] (before step t) and backward beta[t] (from step t), in log space."""
    alpha = np.full((A.T + 1, A.n), -np.inf)
    alpha[0, A.initial] = 0.0
    beta = np.full((A.T + 1, A.n), -np.inf)
    beta[A.T, A.accepting] = 0.0
    with np.errstate(invalid="ignore"):
        for t in range(A.T):
            np.logaddexp.at(alpha[t + 1], A.delta[t].ravel(), (alpha[t][:, None] + W[t][None, :]).ravel())
        for t in range(A.T - 1, -1, -1):
            beta[t] = np.logaddexp.reduce(beta[t + 1][A.delta[t]] + W[t][None, :], axis=1)
    return alpha, beta


def _log_free_step(A, W):
    """G[t, y] = log sum over traces whose step t is y, all other steps weighted by W."""
    alpha, beta = _log_passes(A, W)
    G = np.empty((A.T, len(A.alphabet)))
    for t in range(A.T):
        G[t] = np.logaddexp.reduce(alpha[t][:, None] + beta[t + 1][A.delta[t]], axis=0)
    return G, np.logaddexp.reduce(alpha[A.T][A.accepting]) if A.accepting.any() else -np.inf


def _log_q(z):
    z = np.asarray(z, dtype=float)
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def log_prob_sat(A, z):
    return float(_log_passes(A, _log_q(z))[1][0, A.initial])


def cond_table(A, z):
    """[T, n]: P(Sat | a_t = x)."""
    return np.exp(_log_free_step(A, _log_q(z))[0])


def posterior(A, z):
    """[T, n]: mu_t(x) = q_t(x) P(Sat | a_t = x) / P(Sat)."""
    log_q = _log_q(z)
    G, log_p = _log_free_step(A, log_q)
    return np.exp(log_q + G - log_p)


def log_sat_size(A):
    return float(_log_passes(A, np.zeros((A.T, len(A.alphabet))))[1][0, A.initial])


def _mismatch(A, a):
    return (np.arange(len(A.alphabet))[None, :] != A.labels(a)[:, None]).astype(float)  # [T, n]


def e_beta(A, a, beta):
    """E_beta(a) = -log sum_{a' in Sat} exp(-beta d(a, a'))."""
    return -float(_log_passes(A, -beta * _mismatch(A, a))[1][0, A.initial])


def e_beta_table(A, a, beta):
    G = _log_free_step(A, -beta * _mismatch(A, a))[0]  # [T, y]
    k = len(A.alphabet)
    cost = -beta * (np.arange(k)[:, None] != np.arange(k)[None, :])  # [x, y]
    return -np.logaddexp.reduce(G[:, None, :] + cost[None, :, :], axis=2)


# ------------------------------------------------------------------ (min, count) semiring


def _min_passes(A, C):
    """Forward (F, N): least cost to each state and the number of prefixes reaching it;
    backward B: least cost from each state to acceptance."""
    F = np.full((A.T + 1, A.n), np.inf)
    F[0, A.initial] = 0.0
    N = np.zeros((A.T + 1, A.n), dtype=object)
    N[0, A.initial] = 1
    B = np.full((A.T + 1, A.n), np.inf)
    B[A.T, A.accepting] = 0.0
    for t in range(A.T):
        idx = A.delta[t].ravel()
        vals = (F[t][:, None] + C[t][None, :]).ravel()
        np.minimum.at(F[t + 1], idx, vals)
        hit = np.isfinite(vals) & (vals == F[t + 1][idx])
        counts = np.broadcast_to(N[t][:, None], A.delta[t].shape).ravel()
        np.add.at(N[t + 1], idx[hit], counts[hit])
    for t in range(A.T - 1, -1, -1):
        B[t] = (B[t + 1][A.delta[t]] + C[t][None, :]).min(axis=1)
    return F, N, B


def dopt(A, a):
    """(d_opt, N_opt) of a; (None, 0) when Sat_T is empty."""
    F, N, _ = _min_passes(A, _mismatch(A, a))
    final = F[A.T][A.accepting]
    if not np.isfinite(final).any():
        return None, 0
    d = final.min()
    return int(d), int(sum(N[A.T][A.accepting][final == d]))


def dopt_table(A, a):
    """[T, n] float array: d_opt of a with a_t replaced by x (inf if Sat_T is empty)."""
    F, _, B = _min_passes(A, _mismatch(A, a))
    k = len(A.alphabet)
    H = np.stack([(F[t][:, None] + B[t + 1][A.delta[t]]).min(axis=0) for t in range(A.T)])  # [T, y]
    return (H[:, None, :] + (np.arange(k)[:, None] != np.arange(k)[None, :])).min(axis=2)

"""Exhaustive-enumeration reference for the milestone-0 tests.

Every exact quantity the `exact` subpackage computes by dynamic programming is
recomputed here by listing all |alphabet|**T traces. Taken from the
milestone -1 checking script (control E0 and the toy machine of the
protocol's energy map). Deliberately naive: it must share no code with the
modules it checks, apart from the oracle, which is the ground truth (L1).
"""

import itertools
import math

from constrained_trace_ebm import fsm as FS
from constrained_trace_ebm import oracle

EVENTS = FS.EVENTS

# Control E0 of milestone -1: 6**4 + 6**4 + 6**5 = 10 368 traces.
E0_CASES = (
    ("handshake_k2", lambda: FS.handshake(k=2), 4),
    ("arbiter_k2", lambda: FS.arbiter(k=2), 4),
    ("handshake_k3", lambda: FS.handshake(k=3), 5),
)


def all_traces(alphabet, T):
    return list(itertools.product(alphabet, repeat=T))


def spec_valid(spec):
    """The oracle as a predicate on event tuples."""
    return lambda a: oracle.check(spec, FS.Trace(events=tuple(a))).valid


def sat_set(valid, alphabet, T):
    return [a for a in all_traces(alphabet, T) if valid(a)]


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def trace_prob(q, a, alphabet):
    """Product law: q[t][x] is the probability of event alphabet[x] at step t."""
    idx = {e: i for i, e in enumerate(alphabet)}
    return math.prod(q[t][idx[e]] for t, e in enumerate(a))


def prob_sat(q, sat, alphabet):
    """P_q(Sat) as a plain sum over the valid traces."""
    return sum(trace_prob(q, a, alphabet) for a in sat)


def cond_table(q, sat, alphabet):
    """P(Sat | a_t = x) for every step t and event x (theorem 3.2)."""
    T = len(q)
    out = []
    for t in range(T):
        row = []
        for x, e in enumerate(alphabet):
            mass = sum(trace_prob(q, a, alphabet) for a in sat if a[t] == e)
            row.append(mass / q[t][x])
        out.append(row)
    return out


def d_opt(a, sat):
    """Minimum Hamming repair distance and number of optimal repairs."""
    dists = [hamming(a, b) for b in sat]
    d = min(dists)
    return d, dists.count(d)


def neighbours(a, alphabet):
    """Every trace at Hamming distance exactly 1."""
    for t in range(len(a)):
        for x in alphabet:
            if x != a[t]:
                yield a[:t] + (x,) + a[t + 1 :]


# ------------------------------------------------- toy machine of the energy map
TOY_EVENTS = ("req", "ack", "tick")
TOY_T = 6
TOY_K = 2  # ack at most TOY_K events after req


def toy_valid(a):
    """Undefined transition -> sink; deadline overrun -> REJECT; pending = accepted."""
    s, p = "idle", None
    for x in a:
        if s == "idle":
            if x == "ack":
                return False
            if x == "req":
                s, p = "busy", 0
        else:
            if x == "req":
                return False
            if x == "ack":
                s, p = "idle", None
            else:
                p += 1
                if p >= TOY_K:
                    return False
    return True


def toy_step(state, x):
    """The toy machine as a stepper for E_conf: state (s, p), None = event refused."""
    s, p = state
    if s == "idle":
        if x == "ack":
            return None
        return ("busy", 0) if x == "req" else state
    if x == "req":
        return None
    if x == "ack":
        return ("idle", None)
    return None if p + 1 >= TOY_K else ("busy", p + 1)


TOY_INITIAL = ("idle", None)


# ------------------------------------------------- small automata given by their Sat set
def random_sat_cases(k, seed=20261115, alphabet=("0", "1", "2"), T_range=(2, 4)):
    """k random non-empty Sat sets: (alphabet, T, sat) with |Sat| between 1 and half the traces."""
    import random

    rng = random.Random(seed)
    cases = []
    for _ in range(k):
        T = rng.randint(*T_range)
        traces = all_traces(alphabet, T)
        sat = sorted(rng.sample(traces, rng.randint(1, len(traces) // 2)))
        cases.append((alphabet, T, sat))
    return cases


def centred_logits(a, alphabet, beta):
    """Logit beta on the event taken, 0 elsewhere (the fuzzy trace centred on a)."""
    return [[beta if x == e else 0.0 for x in alphabet] for e in a]


def softmax_rows(z):
    out = []
    for row in z:
        m = max(row)
        w = [math.exp(v - m) for v in row]
        s = sum(w)
        out.append([v / s for v in w])
    return out


def posterior(q, sat, alphabet):
    """mu_t(x) = P(a_t = x | Sat)."""
    p = prob_sat(q, sat, alphabet)
    return [
        [sum(trace_prob(q, a, alphabet) for a in sat if a[t] == e) / p for e in alphabet]
        for t in range(len(q))
    ]


def e_beta(a, sat, beta):
    """E_beta(a) = -log sum_{a' in Sat} exp(-beta d(a, a'))."""
    return -math.log(sum(math.exp(-beta * hamming(a, b)) for b in sat))


def replace(a, t, x):
    return a[:t] + (x,) + a[t + 1 :]

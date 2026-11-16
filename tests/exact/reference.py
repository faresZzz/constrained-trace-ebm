"""Correct brute-force stand-ins for the milestone-0 API (the normal case).

Each namespace below implements the contract stated in the docstring of the
matching test file, by enumeration, on small automata only. They exist to
prove that each check passes on a correct implementation; they are not the
modules, and share no code with them.
"""

import hashlib
import math
import random
from types import SimpleNamespace

import numpy as np

from constrained_trace_ebm import fsm as FS
from constrained_trace_ebm import monitors, oracle
from constrained_trace_ebm.optim import gradient_repair, random_repair
from tests.exact import bruteforce as BF

# ------------------------------------------------------------------ dp


class SatAutomaton:
    """An 'automaton' given by its accepted set; enough for every brute check."""

    def __init__(self, sat, alphabet, T):
        self.sat, self.alphabet, self.T = list(sat), tuple(alphabet), T
        self._set = set(self.sat)

    def accepts(self, a):
        return tuple(a) in self._set


def from_traces(sat, alphabet):
    return SatAutomaton(sat, alphabet, len(sat[0]))


def from_spec(spec, T):
    return SatAutomaton(BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T), BF.EVENTS, T)


def _q(z):
    return BF.softmax_rows(np.asarray(z, dtype=float).tolist())


def log_prob_sat(A, z):
    p = BF.prob_sat(_q(z), A.sat, A.alphabet)
    return math.log(p) if p > 0 else -math.inf


def cond_table(A, z):
    return np.array(BF.cond_table(_q(z), A.sat, A.alphabet))


def posterior(A, z):
    return np.array(BF.posterior(_q(z), A.sat, A.alphabet))


def log_sat_size(A):
    return math.log(len(A.sat)) if A.sat else -math.inf


def counter(A, a0, r):
    return SatAutomaton([b for b in A.sat if BF.hamming(a0, b) <= r], A.alphabet, A.T)


def dopt(A, a):
    return BF.d_opt(tuple(a), A.sat) if A.sat else (None, 0)


def dopt_table(A, a):
    return np.array([[dopt(A, BF.replace(tuple(a), t, e))[0] for e in A.alphabet] for t in range(A.T)])


def e_beta(A, a, beta):
    return BF.e_beta(tuple(a), A.sat, beta)


def e_beta_table(A, a, beta):
    return np.array([[e_beta(A, BF.replace(tuple(a), t, e), beta) for e in A.alphabet] for t in range(A.T)])


dp = SimpleNamespace(
    from_traces=from_traces, from_spec=from_spec, log_prob_sat=log_prob_sat, cond_table=cond_table,
    posterior=posterior, log_sat_size=log_sat_size, counter=counter, dopt=dopt, dopt_table=dopt_table,
    e_beta=e_beta, e_beta_table=e_beta_table,
)

# ------------------------------------------------------------------ rounding


def _round(A, q, rule, cost_factor=1, a0=None):
    """Fix positions left to right; rule 'mu' scores q_t(x) P(Sat|a_t=x), 'p' scores P(Sat|a_t=x).
    Ties keep a0's event when it is among them, else the smallest index (author, 16/11)."""
    q = [list(row) for row in q]
    hist = [BF.prob_sat(q, A.sat, A.alphabet)]
    dead = None
    for t in range(A.T):
        cond = [sum(math.prod(q[s][A.alphabet.index(b[s])] for s in range(A.T) if s != t)
                    for b in A.sat if b[t] == e) for e in A.alphabet]  # P(Sat | a_t = x), division-free
        score = [qx * c for qx, c in zip(q[t], cond)] if rule == "mu" else cond
        keep = A.alphabet.index(a0[t]) if a0 is not None else None
        x = max(range(len(score)), key=lambda i: (score[i], i == keep, -i))
        if dead is None and hist[-1] > 0 and cond[x] == 0:
            dead = t
        q[t] = [1.0 if i == x else 0.0 for i in range(len(score))]
        hist.append(BF.prob_sat(q, A.sat, A.alphabet))
    events = tuple(A.alphabet[row.index(1.0)] for row in q)
    return SimpleNamespace(events=events, feu=3 * A.T * cost_factor, p_history=hist, first_dead_end=dead)


def round_mu(A, a0, beta=6.0):
    return _round(A, _q(BF.centred_logits(a0, A.alphabet, beta)), "mu", a0=a0)


def round_p(A, a0, beta=6.0):
    return _round(A, _q(BF.centred_logits(a0, A.alphabet, beta)), "p", a0=a0)


def round_counter(A, a0, r):
    n = len(A.alphabet)
    return _round(counter(A, a0, r), [[1.0 / n] * n for _ in range(A.T)], "p", cost_factor=r + 2, a0=a0)


def beta_star(A):
    return log_sat_size(A) + 1.0


rounding = SimpleNamespace(round_mu=round_mu, round_p=round_p, round_counter=round_counter, beta_star=beta_star)

# ------------------------------------------------------------------ energies


def spec_stepper(spec):
    mon = monitors.compile_monitor(spec)

    def step(state, ev):
        s, m = state
        tgt = spec.fsm.transitions.get((s, ev))
        if tgt is None:
            return None
        m2 = mon.delta[m][s][FS.EVENTS.index(ev)]
        return None if m2 == monitors.REJECT else (tgt, m2)

    return (spec.fsm.initial, mon.initial), step


def e_conf(stepper, a):
    state, step = stepper
    n = 0
    for x in a:
        nxt = step(state, x)
        if nxt is None:
            n += 1
        else:
            state = nxt
    return n


def e_conf_table(stepper, a, alphabet):
    a = tuple(a)
    return np.array([[e_conf(stepper, BF.replace(a, t, e)) for e in alphabet] for t in range(len(a))])


def greedy_descent(table_fn, a0, alphabet, is_valid, max_steps=None):
    a = tuple(a0)
    path = [a]
    steps = len(a) if max_steps is None else max_steps
    for _ in range(steps):
        if is_valid(a):
            return SimpleNamespace(path=path, outcome="valid")
        table = np.asarray(table_fn(a))
        here = table[0][alphabet.index(a[0])]
        best = min(((table[t][x], t, x) for t in range(len(a)) for x, e in enumerate(alphabet) if e != a[t]))
        if best[0] >= here:
            return SimpleNamespace(path=path, outcome="valley")
        a = BF.replace(a, best[1], alphabet[best[2]])
        path.append(a)
    return SimpleNamespace(path=path, outcome="valid" if is_valid(a) else "out_of_steps")


energies = SimpleNamespace(spec_stepper=spec_stepper, e_conf=e_conf, e_conf_table=e_conf_table,
                           greedy_descent=greedy_descent)

# ------------------------------------------------------------------ simultaneous


def start(a0, alphabet, beta=6.0, noise=0.0, rng=None):
    z = np.array(BF.centred_logits(a0, alphabet, beta), dtype=float)
    if noise:
        z = z + rng.normal(size=z.shape) * noise
    return z


def step(A, z):
    with np.errstate(divide="ignore"):
        return np.log(posterior(A, z))


def descend(A, z0, max_iter=200):
    z, lp = np.asarray(z0, dtype=float), log_prob_sat(A, z0)
    it = 0
    while it < max_iter:
        z2 = step(A, z)
        lp2 = log_prob_sat(A, z2)
        it += 1
        gain, z, lp = lp2 - lp, z2, lp2
        if gain < 1e-12:
            break
    p = math.exp(lp)
    outcome = "success" if p > 1 - 1e-9 else ("saddle" if p < 0.99 else "slow")
    events = tuple(A.alphabet[int(np.argmax(row))] for row in z)
    return SimpleNamespace(outcome=outcome, p_final=p, iterations=it, events=events, feu=3 * it)


simultaneous = SimpleNamespace(start=start, step=step, descend=descend)

# ------------------------------------------------------------------ samplers (contract stand-ins)


def random_sampler(spec, a0, rng, budget):
    return random_repair(spec, a0, rng, budget=budget)


def cem_sampler(spec, a0, rng, budget):
    # stand-in for the contract only (budget, reproducibility); the CEM itself is the module's job
    return random_repair(spec, a0, rng, budget=30 * max(1, budget // 30))


samplers = SimpleNamespace(random_sampler=random_sampler, cem_sampler=cem_sampler)

# ------------------------------------------------------------------ rock5_variants (contract stand-ins)

ARMS = {
    "G0": {}, "G1": {"start_at_a0": True}, "G2": {"check_iterates": True}, "G3": {"anneal": True},
    "G4": {"reset_adam": True}, "G5": {"radius": 4},
}
ARMS["G6"] = {k: v for g in ("G1", "G2", "G3", "G4", "G5") for k, v in ARMS[g].items()}


def repair(spec, a0, rng, *, start_at_a0=False, **_switches):
    # stand-in: G0 is the frozen arm itself; a start at a0 makes the arm seed-free
    return gradient_repair(spec, a0, random.Random(0) if start_at_a0 else rng)


rock5_variants = SimpleNamespace(ARMS=ARMS, repair=repair)

# ------------------------------------------------------------------ run (contract stand-in)

MASTER_SEED = 20261115
RUN_ARMS = (
    ["R1", "R1*", "R2", "R3", "R4"] + [f"G{k}" for k in range(7)] + ["U0", "U1", "U2"]
    + [f"S{s}_m{m}" for s in (1, 2) for m in (1, 4, 16)]
)
DETERMINISTIC_ARMS = frozenset({"R1", "R1*", "R2", "R3", "R4", "G1", "G6", "U0"})


def derive_seed(arm, instance_id, rep):
    h = hashlib.sha256(f"{MASTER_SEED}|{arm}|{instance_id}|{rep}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def run_arm(arm, spec, inst, rep=0):
    if arm in DETERMINISTIC_ARMS:
        events = tuple(inst.optimal_repair)
    else:
        rng = random.Random(derive_seed(arm, inst.instance_id, rep))
        events = tuple(rng.choice(FS.EVENTS) for _ in inst.start_events)
    verdict = oracle.check(spec, FS.Trace(events=events))
    return {"arm": arm, "events": events, "valid": verdict.valid, "feu": 0}


run = SimpleNamespace(MASTER_SEED=MASTER_SEED, ARMS=RUN_ARMS, DETERMINISTIC_ARMS=DETERMINISTIC_ARMS,
                      derive_seed=derive_seed, run_arm=run_arm)

# ------------------------------------------------------------------ registry (the intended implementation)

EXPLORATION_FILE = "docs/jalon0/exploration_ids.txt"
_CACHE = {}


def corpus():
    """The frozen v2 corpus, loaded once per test run."""
    from constrained_trace_ebm.dataset import load_corpus

    if "corpus" not in _CACHE:
        _CACHE["corpus"] = load_corpus()
    return _CACHE["corpus"]


class GuardedCorpus:
    """Serves the dev tuning split only; any other split raises (P6)."""

    def __init__(self, corpus):
        self._corpus = corpus

    def pairs_for_tuning_split(self, split):
        from constrained_trace_ebm.dataset import DEV

        if split != DEV:
            raise PermissionError(f"milestone 0 reads the dev split only, not {split!r}")
        return self._corpus.pairs_for_tuning_split(DEV)

    def pairs_for_split(self, split):
        return self.pairs_for_tuning_split(split)


def guarded(corpus):
    return GuardedCorpus(corpus)


def dev_registry(corpus):
    from constrained_trace_ebm.dataset import DEV
    from constrained_trace_ebm.synthesis import build_repair_registry

    if id(corpus) not in _CACHE:
        _CACHE[id(corpus)] = build_repair_registry(guarded(corpus), split=DEV)[0]
    return _CACHE[id(corpus)]


def exploration_ids():
    with open(EXPLORATION_FILE) as f:
        return frozenset(line.strip() for line in f if line.strip())


def split(instances, ids):
    by_id = {i.instance_id: i for i in instances}
    exploration = [by_id[x] for x in sorted(ids)]
    cells = {(i.spec_id, i.tier) for i in exploration}
    return exploration, [i for i in instances if (i.spec_id, i.tier) not in cells]


registry = SimpleNamespace(guarded=guarded, dev_registry=dev_registry, exploration_ids=exploration_ids,
                           split=split)

REFERENCE = SimpleNamespace(dp=dp, rounding=rounding, energies=energies, simultaneous=simultaneous,
                            samplers=samplers, rock5_variants=rock5_variants, run=run, registry=registry)

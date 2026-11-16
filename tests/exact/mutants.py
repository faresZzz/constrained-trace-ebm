"""Deliberately broken copies of the reference (the abnormal case).

Each mutant changes one thing, the way a real bug would. A check listed against
a mutant must reject it with an AssertionError; that is the proof the check
tests what it claims (project rule 31).
"""

import math
import random
from types import SimpleNamespace

import numpy as np

from constrained_trace_ebm import fsm as FS
from constrained_trace_ebm import oracle
from constrained_trace_ebm.optim import gradient_repair, random_repair
from tests.exact import bruteforce as BF
from tests.exact import reference as R


def _with(module, **overrides):
    """REFERENCE with `module` replaced by a copy carrying `overrides`."""
    ns = SimpleNamespace(**{**vars(getattr(R.REFERENCE, module)), **overrides})
    return SimpleNamespace(**{**vars(R.REFERENCE), module: ns})


# ------------------------------------------------------------------ dp
def _drop_one_trace():
    """The forward pass loses one accepting path (e.g. an off-by-one on the last step)."""
    def drop(A):
        return R.SatAutomaton(A.sat[:-1], A.alphabet, A.T)
    return _with("dp", from_traces=lambda sat, al: drop(R.from_traces(sat, al)),
                 from_spec=lambda spec, T: drop(R.from_spec(spec, T)))


def _posterior_unnormalised():
    """mu returned as P(Sat | a_t = x): the q_t(x) factor is forgotten."""
    def post(A, z):
        c = R.cond_table(A, z)
        return c / c.sum(axis=1, keepdims=True)
    return _with("dp", posterior=post)


def _counter_strict():
    """The counter rejects at r instead of r + 1 (strict inequality)."""
    return _with("dp", counter=lambda A, a0, r: R.SatAutomaton(
        [b for b in A.sat if BF.hamming(a0, b) < r], A.alphabet, A.T))


def _dopt_count_one():
    """The (min, count) recursion keeps the minimum but not the count."""
    return _with("dp", dopt=lambda A, a: (R.dopt(A, a)[0], 1 if A.sat else 0))


def _dopt_table_unchanged():
    """The neighbour table forgets the replacement: d_opt(a) everywhere."""
    return _with("dp", dopt_table=lambda A, a: np.full((A.T, len(A.alphabet)), R.dopt(A, a)[0]))


def _empty_dopt_zero():
    """An empty Sat reported as distance 0 instead of (None, 0)."""
    return _with("dp", dopt=lambda A, a: R.dopt(A, a) if A.sat else (0, 0))


def _e_beta_hard():
    """E_beta replaced by its upper bound beta * d_opt (the log-sum-exp is skipped)."""
    eb = lambda A, a, beta: beta * R.dopt(A, a)[0]
    return _with("dp", e_beta=eb, e_beta_table=lambda A, a, beta: np.array(
        [[eb(A, BF.replace(tuple(a), t, e), beta) for e in A.alphabet] for t in range(A.T)]))


# ------------------------------------------------------------------ rounding
def _mu_is_p():
    """R1 coded with rule P (the q_t(x) factor is dropped)."""
    return _with("rounding", round_mu=R.round_p)


def _p_is_mu():
    """R2 coded with rule mu."""
    return _with("rounding", round_p=R.round_mu)


def _forget_last_position():
    """The loop stops one round early: the last event stays as in a0."""
    def wrap(f):
        def g(A, a0, *args, **kw):
            res = f(A, a0, *args, **kw)
            return SimpleNamespace(**{**vars(res), "events": res.events[:-1] + (tuple(a0)[-1],)})
        return g
    return _with("rounding", round_mu=wrap(R.round_mu), round_p=wrap(R.round_p))


def _p_history_missing_start():
    """p_history records the rounds but not the starting P."""
    def g(A, a0, beta=6.0):
        res = R.round_p(A, a0, beta)
        return SimpleNamespace(**{**vars(res), "p_history": res.p_history[1:]})
    return _with("rounding", round_p=g)


def _counter_radius_plus_one():
    """round_counter builds its automaton with r + 1."""
    return _with("rounding", round_counter=lambda A, a0, r: R.round_counter(A, a0, r + 1))


def _counter_ignored():
    """round_counter forgets the counter and runs rule P on A from a uniform start."""
    def g(A, a0, r):
        n = len(A.alphabet)
        return R._round(A, [[1.0 / n] * n for _ in range(A.T)], "p", cost_factor=r + 2)
    return _with("rounding", round_counter=g)


def _ties_smallest_index():
    """Ties go to the smallest event index even when a0's own event is tied (the rule before 16/11)."""
    n = lambda A: len(A.alphabet)
    return _with(
        "rounding",
        round_mu=lambda A, a0, beta=6.0: R._round(A, R._q(BF.centred_logits(a0, A.alphabet, beta)), "mu"),
        round_p=lambda A, a0, beta=6.0: R._round(A, R._q(BF.centred_logits(a0, A.alphabet, beta)), "p"),
        round_counter=lambda A, a0, r: R._round(R.counter(A, a0, r), [[1.0 / n(A)] * n(A)] * A.T, "p",
                                                cost_factor=r + 2),
    )


def _feu_two_per_round():
    """FEU counted 2 per round (the backward pass charged 1)."""
    def g(A, a0, beta=6.0):
        res = R.round_mu(A, a0, beta)
        return SimpleNamespace(**{**vars(res), "feu": 2 * A.T})
    return _with("rounding", round_mu=g)


def _alternating_order():
    """Hidden state: every other call fixes positions right to left."""
    flip = {"n": 0}

    def g(A, a0, beta=6.0):
        flip["n"] += 1
        if flip["n"] % 2:
            return R.round_mu(A, a0, beta)
        rev = R.SatAutomaton([b[::-1] for b in A.sat], A.alphabet, A.T)
        res = R.round_mu(rev, tuple(a0)[::-1], beta)
        return SimpleNamespace(**{**vars(res), "events": res.events[::-1]})
    return _with("rounding", round_mu=g)


# ------------------------------------------------------------------ energies
def _greedy_no_valid_stop():
    """The descent does not stop at the first valid trace."""
    def g(table_fn, a0, alphabet, is_valid, max_steps=None):
        return R.greedy_descent(table_fn, a0, alphabet, lambda a: False, max_steps)
    return _with("energies", greedy_descent=g)


def _valley_reported_valid():
    """Any stop is reported as 'valid'."""
    def g(*args, **kw):
        res = R.greedy_descent(*args, **kw)
        return SimpleNamespace(path=res.path, outcome="valid")
    return _with("energies", greedy_descent=g)


def _e_conf_fsm_only():
    """The monitor is forgotten: only undefined FSM transitions are refused."""
    def stepper(spec):
        def step(s, ev):
            return spec.fsm.transitions.get((s, ev))
        return spec.fsm.initial, step
    return _with("energies", spec_stepper=stepper)


def _e_conf_stop_at_first():
    """Counting stops at the first refused event (oracle-style), so E_conf is 0 or 1."""
    return _with("energies", e_conf=lambda stepper, a: min(1, R.e_conf(stepper, a)),
                 e_conf_table=lambda st, a, al: np.minimum(1, R.e_conf_table(st, a, al)))


# ------------------------------------------------------------------ simultaneous
def _step_cond_not_posterior():
    """U sets q_t to P(Sat | a_t = x) normalised, not to mu_t."""
    def step(A, z):
        c = R.cond_table(A, z)
        with np.errstate(divide="ignore"):
            return np.log(c / c.sum(axis=1, keepdims=True))
    return _with("simultaneous", step=step)


def _descend_feu_two():
    def d(A, z0, max_iter=200):
        res = R.descend(A, z0, max_iter)
        return SimpleNamespace(**{**vars(res), "feu": 2 * res.iterations})
    return _with("simultaneous", descend=d)


def _noise_ignored():
    return _with("simultaneous", start=lambda a0, al, beta=6.0, noise=0.0, rng=None: R.start(a0, al, beta))


def _noise_unseeded():
    return _with("simultaneous", start=lambda a0, al, beta=6.0, noise=0.0, rng=None:
                 R.start(a0, al, beta, noise, np.random.default_rng()))


# ------------------------------------------------------------------ samplers
def _sampler_ignores_budget():
    return _with("samplers", random_sampler=lambda spec, a0, rng, budget: random_repair(spec, a0, rng),
                 cem_sampler=lambda spec, a0, rng, budget: random_repair(spec, a0, rng))


def _sampler_unseeded():
    return _with("samplers",
                 random_sampler=lambda spec, a0, rng, budget: random_repair(spec, a0, random.Random(), budget=budget),
                 cem_sampler=lambda spec, a0, rng, budget: random_repair(spec, a0, random.Random(), budget=budget))


# ------------------------------------------------------------------ rock5_variants
def _g0_other_renorm():
    """G0 run with the other reading of the softmax renormalisation."""
    return _with("rock5_variants", repair=lambda spec, a0, rng, **sw:
                 gradient_repair(spec, a0, rng, renorm="sharpening") if not sw else R.repair(spec, a0, rng, **sw))


def _start_uses_rng():
    """start_at_a0 ignored: G1 and G6 still draw their start from the seed."""
    return _with("rock5_variants", repair=lambda spec, a0, rng, **sw: gradient_repair(spec, a0, rng))


def _g6_incomplete():
    arms = {**R.ARMS, "G6": {k: v for k, v in R.ARMS["G6"].items() if k != "radius"}}
    return _with("rock5_variants", ARMS=arms)


# ------------------------------------------------------------------ run
def _seed_ignores_rep():
    return _with("run", derive_seed=lambda arm, iid, rep: R.derive_seed(arm, iid, 0))


def _arm_list_missing_r1_star():
    return _with("run", ARMS=[a for a in R.RUN_ARMS if a != "R1*"])


def _deterministic_arm_uses_seed():
    """R1 accidentally routed through the seeded random path."""
    def run_arm(arm, spec, inst, rep=0):
        if arm == "R1":
            return R.run_arm("U1", spec, inst, rep)
        return R.run_arm(arm, spec, inst, rep)
    return _with("run", run_arm=run_arm)


def _skips_oracle():
    """The arm's own score is trusted: 'valid' set without calling the oracle."""
    def run_arm(arm, spec, inst, rep=0):
        return {"arm": arm, "events": tuple(inst.optimal_repair), "valid": True, "feu": 0}
    return _with("run", run_arm=run_arm)


def _energy_steps_off_by_one():
    """Descent length counted as len(path), a0 included."""
    def energy_rows(spec, inst):
        return [{**r, "steps": r["steps"] + 1} for r in R.energy_rows(spec, inst)]
    return _with("run", energy_rows=energy_rows)


def _energy_dopt_is_e_conf():
    """The d_opt row runs on the E_conf table (a key mix-up in the table dict)."""
    def energy_rows(spec, inst):
        rows = R.energy_rows(spec, inst)
        conf = next(r for r in rows if r["energy"] == "E_conf")
        return [{**conf, "energy": "d_opt"} if r["energy"] == "d_opt" else r for r in rows]
    return _with("run", energy_rows=energy_rows)


def _facts_nopt_one():
    """N_opt reported as 1 (the min kept, the count lost)."""
    def instance_facts(spec, inst):
        return {**R.instance_facts(spec, inst), "n_opt": 1}
    return _with("run", instance_facts=instance_facts)


def _facts_machine_is_spec():
    """The bootstrap unit taken from spec_id instead of fsm_hash."""
    def instance_facts(spec, inst):
        f = R.instance_facts(spec, inst)
        return {**f, "fsm_hash": f["spec_id"]}
    return _with("run", instance_facts=instance_facts)


# ------------------------------------------------------------------ analysis
def _optimal_ignores_validity():
    """Optimality read from the distance alone: an invalid trace at d_opt counts."""
    def trace_metrics(rows, d_opt):
        m = R.trace_metrics(rows, d_opt)
        return {**m, "optimal": sum(r["hamming"] == d_opt for r in rows) / len(rows)}
    return _with("analysis", trace_metrics=trace_metrics)


def _boot_by_trace():
    """The bootstrap resamples traces, not machines (the chained traces look independent)."""
    class ByTrace(R.ClusterBoot):
        def __init__(self, labels, B=10_000, seed=20261115):
            super().__init__(range(len(list(labels))), B, seed)
    return _with("analysis", ClusterBoot=ByTrace)


def _boot_unpaired():
    """Each arm gets its own draws: the comparison is no longer paired."""
    class Unpaired(R.ClusterBoot):
        def __init__(self, labels, B=10_000, seed=20261115):
            self._args, self._calls = (list(labels), B, seed), 0
            super().__init__(labels, B, seed)

        def mean(self, v, mask=None):
            self._calls += 1
            labels, B, seed = self._args
            return R.ClusterBoot(labels, B, seed + self._calls).mean(v, mask)
    return _with("analysis", ClusterBoot=Unpaired)


def _reading_no_tolerance():
    """A bound of 3e-17 (float noise) read as excluding zero."""
    def reading(obs, lo, hi, sign):
        a, b = sorted((sign * lo, sign * hi))
        return "confirmed" if a > 0 else ("contradicted" if b < 0 else "undecided")
    return _with("analysis", reading=reading)


def _reading_ignores_sign():
    """The predicted direction is forgotten: any interval above zero is 'confirmed'."""
    def reading(obs, lo, hi, sign):
        return R.reading(obs, lo, hi, +1)
    return _with("analysis", reading=reading)


def _guard_needs_more_than_20():
    """'fewer than 20' coded as 'at most 20': a group of exactly 20 is dropped."""
    def kept_strata(counts, minimum=20):
        return R.kept_strata(counts, minimum + 1)
    return _with("analysis", kept_strata=kept_strata)


def _strata_unweighted():
    """d_opt strata averaged with equal weights instead of n_d / n."""
    def stratified_diff(boot, y, group, stratum, strata):
        parts = [R.stratified_diff(boot, y, group, stratum, [d]) for d in strata]
        return sum(parts) / len(parts)
    return _with("analysis", stratified_diff=stratified_diff)


def _logit_ignores_weights():
    """The bootstrap weights are dropped from the fit (every draw refits the observed sample)."""
    def logit_fit(y, X, w, *args, **kw):
        return R.logit_fit(y, X, np.ones(len(y)))
    return _with("analysis", logit_fit=logit_fit)


def _logit_is_linear():
    """Least squares on y instead of the logistic model."""
    def logit_fit(y, X, w, *args, **kw):
        sw = np.sqrt(np.asarray(w, float))
        return np.linalg.lstsq(np.asarray(X, float) * sw[:, None], np.asarray(y, float) * sw, rcond=None)[0]
    return _with("analysis", logit_fit=logit_fit)


def _share_over_r4():
    """The gap forgotten: (Gk - G0) / R4."""
    def share(gk, g0, r4):
        return (np.asarray(gk) - np.asarray(g0)) / np.asarray(r4)
    return _with("analysis", share=share)


def _cost_largest_m():
    """The largest budget reaching the target instead of the smallest."""
    def cost_ratio(target, rates):
        reached = [m for m in sorted(rates) if rates[m] >= target]
        return reached[-1] if reached else f">{max(rates)}"
    return _with("analysis", cost_ratio=cost_ratio)


# ------------------------------------------------------------------ registry
def _guard_open():
    """The guard refuses nothing (it answers an empty tuple without reading the split)."""
    class Open(R.GuardedCorpus):
        def pairs_for_tuning_split(self, split):
            from constrained_trace_ebm.dataset import DEV

            return self._corpus.pairs_for_tuning_split(DEV) if split == DEV else ()
    return _with("registry", guarded=Open)


def _split_drops_ids_only():
    """Confirmation removes the 90 exploration traces but keeps their cells."""
    def split(instances, ids):
        exploration = [i for i in instances if i.instance_id in ids]
        return exploration, [i for i in instances if i.instance_id not in ids]
    return _with("registry", split=split)


def _registry_drops_a_cell():
    """One (spec, tier) cell lost while building the registry."""
    def dev(corpus):
        inst = R.dev_registry(corpus)
        cell = (inst[0].spec_id, inst[0].tier)
        return tuple(i for i in inst if (i.spec_id, i.tier) != cell)
    return _with("registry", dev_registry=dev)


def _exploration_ids_truncated():
    return _with("registry", exploration_ids=lambda: frozenset(sorted(R.exploration_ids())[:-1]))


MUTANTS = {name[1:]: fn for name, fn in globals().items() if name.startswith("_") and callable(fn)
           and name not in ("_with",)}

from tests.exact.mutants_carte import MUTANTS_CARTE  # noqa: E402  (written apart, task 8)

MUTANTS.update(MUTANTS_CARTE)

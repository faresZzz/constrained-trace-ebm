"""T4, T10 (rounding part), T13 (rounding part) -- `exact/rounding.py` (protocol task 5).

Expected API (automata from `exact/dp.py`; positions fixed left to right):

    rounding.round_mu(A, a0, beta=6.0)   R1: x* = argmax q_t(x) P(Sat | a_t = x)
    rounding.round_p(A, a0, beta=6.0)    R2: x* = argmax P(Sat | a_t = x)
    rounding.round_counter(A, a0, r)     R3 (r = d_opt) / R4 (r = 3): rule P on
                                         dp.counter(A, a0, r), uniform start
    rounding.beta_star(A)                log|Sat_T| + 1 (theorem 4.4 ii), for R1*

Each returns an object with
    .events          the rounded trace (tuple of labels)
    .feu             FEU spent: 3 per round, so 3T for R1/R2 and 3T(r + 2)
                     for the counter automaton (r + 2 times larger)
    .p_history       P_q(Sat) before the first round and after each round (T + 1 values)
    .first_dead_end  first round whose chosen event makes P zero from a live
                     state (theorem 6.4), None if none
"""

import random

import pytest

from tests.exact import bruteforce as BF
from tests.exact.harness import three_way

TOY_CASES = BF.random_sat_cases(12)
SPEC_CASES = [(name, make(), T) for name, make, T in BF.E0_CASES]


def _starts(alphabet, T, sat, k, seed):
    """Invalid starting traces (valid ones are trivial)."""
    pool = [a for a in BF.all_traces(alphabet, T) if a not in set(sat)]
    return random.Random(seed).sample(pool, min(k, len(pool)))


def _instances(dp, with_specs=True):
    for i, (alphabet, T, sat) in enumerate(TOY_CASES):
        A = dp.from_traces(sat, alphabet)
        for a0 in _starts(alphabet, T, sat, 5, i):
            yield A, sat, a0
    if with_specs:
        for _, spec, T in SPEC_CASES[:1]:
            A = dp.from_spec(spec, T)
            sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
            for a0 in _starts(BF.EVENTS, T, sat, 6, 0):
                yield A, sat, a0


def t4_r1_valid(impl):
    """Theorem 4.4 i: R1 always ends on a valid trace, never through a dead end."""
    for A, sat, a0 in _instances(impl.dp):
        res = impl.rounding.round_mu(A, a0)
        assert tuple(res.events) in set(sat), a0
        assert res.first_dead_end is None


def t4_r2_monotone(impl):
    """Theorem 4.2: R2 ends valid and P never decreases, from P(q0) to 1."""
    for A, sat, a0 in _instances(impl.dp):
        res = impl.rounding.round_p(A, a0)
        assert tuple(res.events) in set(sat), a0
        h = list(res.p_history)
        assert len(h) == len(a0) + 1
        assert all(b >= a - 1e-12 for a, b in zip(h, h[1:]))
        assert h[-1] == pytest.approx(1.0) and res.first_dead_end is None


def t4_r3_dopt(impl):
    """Theorem 4.3 iii: rule P on the counter automaton with r = d_opt returns a shortest repair."""
    for A, sat, a0 in _instances(impl.dp):
        d, _ = BF.d_opt(a0, sat)
        res = impl.rounding.round_counter(A, a0, d)
        assert tuple(res.events) in set(sat) and BF.hamming(a0, res.events) == d, a0


def t4_r1_star_dopt(impl):
    """Theorem 4.4 ii: rule mu with beta = log|Sat| + 1 returns a shortest repair."""
    for A, sat, a0 in _instances(impl.dp):
        d, _ = BF.d_opt(a0, sat)
        res = impl.rounding.round_mu(A, a0, beta=impl.rounding.beta_star(A))
        assert tuple(res.events) in set(sat) and BF.hamming(a0, res.events) == d, a0


def t4_r4_radius(impl):
    """R4 (counter r = 3) stays within 3 events of a0 whenever d_opt <= 3."""
    for A, sat, a0 in _instances(impl.dp):
        if BF.d_opt(a0, sat)[0] <= 3:
            res = impl.rounding.round_counter(A, a0, 3)
            assert tuple(res.events) in set(sat) and BF.hamming(a0, res.events) <= 3, a0


def t4_counterexample(impl):
    """Proposition 4.5: Sat = {001, 110, 111}, a0 = 000; R2 ends at distance 2, R1 at 1."""
    sat = [tuple(s) for s in ("001", "110", "111")]
    A = impl.dp.from_traces(sat, ("0", "1"))
    a0 = tuple("000")
    assert BF.hamming(a0, impl.rounding.round_p(A, a0).events) == 2
    assert BF.hamming(a0, impl.rounding.round_mu(A, a0).events) == 1


def t10_rounding_feu(impl):
    """FEU: 3 per round, so 3T for R1/R2 and 3T(r + 2) on the counter automaton."""
    for A, sat, a0 in _instances(impl.dp, with_specs=False):
        T = len(a0)
        assert impl.rounding.round_mu(A, a0).feu == 3 * T
        assert impl.rounding.round_p(A, a0).feu == 3 * T
        assert impl.rounding.round_counter(A, a0, 3).feu == 3 * T * 5


def t13_rounding_deterministic(impl):
    """Two calls on the same instance return the same trace."""
    for A, sat, a0 in _instances(impl.dp, with_specs=False):
        assert impl.rounding.round_mu(A, a0).events == impl.rounding.round_mu(A, a0).events
        assert impl.rounding.round_p(A, a0).events == impl.rounding.round_p(A, a0).events


def t4_ties_keep_a0(impl):
    """Ties keep a0's event (author, 16/11). Sat = traces ending in 0, a0 = 211: the
    first two rounds are exact ties, so R2 and R4 return 210, one change (d_opt)."""
    al = ("0", "1", "2")
    sat = [a for a in BF.all_traces(al, 3) if a[-1] == "0"]
    A = impl.dp.from_traces(sat, al)
    a0 = tuple("211")
    assert tuple(impl.rounding.round_p(A, a0).events) == tuple("210")
    assert tuple(impl.rounding.round_counter(A, a0, 3).events) == tuple("210")


CHECKS = {
    "T4_r1_valid": (t4_r1_valid, ["forget_last_position"]),
    "T4_r2_monotone": (t4_r2_monotone, ["forget_last_position", "p_history_missing_start"]),
    "T4_r3_dopt": (t4_r3_dopt, ["counter_radius_plus_one"]),
    "T4_r1_star_dopt": (t4_r1_star_dopt, ["mu_is_p"]),
    "T4_r4_radius": (t4_r4_radius, ["counter_ignored"]),
    "T4_counterexample": (t4_counterexample, ["mu_is_p", "p_is_mu"]),
    "T10_rounding_feu": (t10_rounding_feu, ["feu_two_per_round"]),
    "T4_ties_keep_a0": (t4_ties_keep_a0, ["ties_smallest_index"]),
    "T13_rounding_deterministic": (t13_rounding_deterministic, ["alternating_order"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("dp", "rounding"))

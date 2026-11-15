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

import numpy as np
import pytest

from tests.exact import bruteforce as BF

try:
    from constrained_trace_ebm.exact import dp, rounding
except ImportError:
    dp = rounding = None

TOY_CASES = BF.random_sat_cases(12)
SPEC_CASES = [(name, make(), T) for name, make, T in BF.E0_CASES]


@pytest.fixture(autouse=True)
def _module_written():
    if rounding is None:
        pytest.fail("exact/rounding.py is not written yet (task 5)")


def _starts(alphabet, T, sat, k, seed):
    """Invalid starting traces (valid ones are trivial)."""
    pool = [a for a in BF.all_traces(alphabet, T) if a not in set(sat)]
    return random.Random(seed).sample(pool, min(k, len(pool)))


def _instances():
    for i, (alphabet, T, sat) in enumerate(TOY_CASES):
        A = dp.from_traces(sat, alphabet)
        for a0 in _starts(alphabet, T, sat, 5, i):
            yield A, sat, a0
    for name, spec, T in SPEC_CASES:
        A = dp.from_spec(spec, T)
        sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
        for a0 in _starts(BF.EVENTS, T, sat, 10, 0):
            yield A, sat, a0


# ------------------------------------------------------------------ T4
def test_t4_r1_always_valid_and_no_dead_end():
    """Theorem 4.4 i."""
    for A, sat, a0 in _instances():
        res = rounding.round_mu(A, a0)
        assert res.events in set(sat), a0
        assert res.first_dead_end is None


def test_t4_r2_valid_and_p_never_decreases():
    """Theorem 4.2."""
    for A, sat, a0 in _instances():
        res = rounding.round_p(A, a0)
        assert res.events in set(sat), a0
        assert len(res.p_history) == len(a0) + 1
        assert all(b >= a - 1e-12 for a, b in zip(res.p_history, res.p_history[1:]))
        assert res.p_history[-1] == pytest.approx(1.0)
        assert res.first_dead_end is None


def test_t4_r3_and_r1_star_reach_dopt():
    """Theorem 4.3 iii (counter r = d_opt) and theorem 4.4 ii (beta > log|Sat|)."""
    for A, sat, a0 in _instances():
        d, _ = BF.d_opt(a0, sat)
        r3 = rounding.round_counter(A, a0, d)
        assert r3.events in set(sat) and BF.hamming(a0, r3.events) == d, a0
        r1s = rounding.round_mu(A, a0, beta=rounding.beta_star(A))
        assert r1s.events in set(sat) and BF.hamming(a0, r1s.events) == d, a0


def test_t4_r4_stays_within_radius_3():
    for A, sat, a0 in _instances():
        if BF.d_opt(a0, sat)[0] <= 3:
            res = rounding.round_counter(A, a0, 3)
            assert res.events in set(sat) and BF.hamming(a0, res.events) <= 3


def test_t4_counterexample_rule_p():
    """Proposition 4.5: Sat = {001, 110, 111}, a0 = 000; R2 ends at distance 2, R1 at 1."""
    sat = [tuple(s) for s in ("001", "110", "111")]
    A = dp.from_traces(sat, ("0", "1"))
    a0 = tuple("000")
    assert BF.hamming(a0, rounding.round_p(A, a0).events) == 2
    assert BF.hamming(a0, rounding.round_mu(A, a0).events) == 1


# ------------------------------------------------------------------ T10 (rounding)
def test_t10_rounding_feu():
    for A, sat, a0 in _instances():
        T = len(a0)
        assert rounding.round_mu(A, a0).feu == 3 * T
        assert rounding.round_p(A, a0).feu == 3 * T
        assert rounding.round_counter(A, a0, 3).feu == 3 * T * 5


# ------------------------------------------------------------------ T13 (rounding)
def test_t13_rounding_is_deterministic():
    for A, sat, a0 in _instances():
        assert rounding.round_mu(A, a0).events == rounding.round_mu(A, a0).events
        assert rounding.round_p(A, a0).events == rounding.round_p(A, a0).events

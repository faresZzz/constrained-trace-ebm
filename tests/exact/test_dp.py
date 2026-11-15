"""T1, T2, T3, T5, T6 -- `exact/dp.py`, written before the module (protocol task 4).

Expected API (traces are tuples of labels from `A.alphabet`; logits are numpy
arrays of shape [T, len(alphabet)], q_t = softmax(z_t)):

    dp.from_spec(spec, T)        product automaton FSM x monitor (definition 1.2),
                                 one sink for undefined transitions and REJECT
    dp.from_traces(sat, alphabet)
                                 an automaton (a trie) accepting exactly `sat`
    A.T, A.alphabet, A.accepts(a)
    dp.log_prob_sat(A, z)        log P_q(Sat) by the sum-product forward pass
    dp.cond_table(A, z)          [T, n]: P(Sat | a_t = x)
    dp.posterior(A, z)           [T, n]: mu_t(x) = P(a_t = x | Sat)
    dp.log_sat_size(A)           log |Sat_T|
    dp.counter(A, a0, r)         theorem 4.3: accepts the valid traces within
                                 Hamming distance r of a0
    dp.dopt(A, a)                (d_opt, N_opt) by the (min, count) recursion;
                                 (None, 0) when Sat_T is empty
    dp.dopt_table(A, a)          [T, n]: d_opt of a with a_t replaced by x
    dp.e_beta(A, a, beta)        E_beta(a) = -log sum_{Sat} exp(-beta d(a, a'))
    dp.e_beta_table(A, a, beta)  [T, n]: E_beta of a with a_t replaced by x
"""

import random

import numpy as np
import pytest
import torch

from constrained_trace_ebm import soft
from constrained_trace_ebm.search import min_hamming_repair
from tests.exact import bruteforce as BF

try:
    from constrained_trace_ebm.exact import dp
except ImportError:
    dp = None

RNG = np.random.default_rng(20261115)
TOY_CASES = BF.random_sat_cases(12)
SPEC_CASES = [(name, make(), T) for name, make, T in BF.E0_CASES]


@pytest.fixture(autouse=True)
def _module_written():
    if dp is None:
        pytest.fail("exact/dp.py is not written yet (task 4)")


def _q(z):
    return BF.softmax_rows(z.tolist())


def _random_z(T, n, scale=1.5):
    return RNG.normal(size=(T, n)) * scale


def _invalid_traces(sat, alphabet, T, k):
    pool = [a for a in BF.all_traces(alphabet, T) if a not in set(sat)]
    return random.Random(7).sample(pool, min(k, len(pool)))


# ------------------------------------------------------------------ T1
@pytest.mark.parametrize("case", range(len(TOY_CASES)))
def test_t1_prob_toy(case):
    alphabet, T, sat = TOY_CASES[case]
    A = dp.from_traces(sat, alphabet)
    assert A.T == T and {a for a in BF.all_traces(alphabet, T) if A.accepts(a)} == set(sat)
    for _ in range(3):
        z = _random_z(T, len(alphabet))
        assert np.exp(dp.log_prob_sat(A, z)) == pytest.approx(BF.prob_sat(_q(z), sat, alphabet), abs=1e-12)
    assert dp.log_sat_size(A) == pytest.approx(np.log(len(sat)), abs=1e-12)


@pytest.mark.parametrize("name,spec,T", SPEC_CASES, ids=[c[0] for c in SPEC_CASES])
def test_t1_prob_spec(name, spec, T):
    A = dp.from_spec(spec, T)
    sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
    assert all(A.accepts(a) == (a in set(sat)) for a in BF.all_traces(BF.EVENTS, T))
    assert dp.log_sat_size(A) == pytest.approx(np.log(len(sat)), abs=1e-12)
    for _ in range(3):
        z = _random_z(T, len(BF.EVENTS))
        lp = dp.log_prob_sat(A, z)
        assert lp == pytest.approx(soft.log_satisfaction(spec, torch.tensor(z)).item(), abs=1e-10)
        assert np.exp(lp) == pytest.approx(BF.prob_sat(_q(z), sat, BF.EVENTS), abs=1e-12)


# ------------------------------------------------------------------ T2
@pytest.mark.parametrize("case", range(len(TOY_CASES)))
def test_t2_tables_toy(case):
    alphabet, T, sat = TOY_CASES[case]
    A = dp.from_traces(sat, alphabet)
    z = _random_z(T, len(alphabet))
    q = _q(z)
    np.testing.assert_allclose(dp.cond_table(A, z), BF.cond_table(q, sat, alphabet), atol=1e-12)
    np.testing.assert_allclose(dp.posterior(A, z), BF.posterior(q, sat, alphabet), atol=1e-12)


@pytest.mark.parametrize("name,spec,T", SPEC_CASES, ids=[c[0] for c in SPEC_CASES])
def test_t2_gradient_is_q_minus_mu(name, spec, T):
    """Theorem 3.2 c: d(-log P)/dz_t(x) = q_t(x) - mu_t(x), against soft.py's autograd."""
    A = dp.from_spec(spec, T)
    z = _random_z(T, len(BF.EVENTS))
    zt = torch.tensor(z, requires_grad=True)
    (grad,) = torch.autograd.grad(-soft.log_satisfaction(spec, zt), zt)
    q = np.array(_q(z))
    np.testing.assert_allclose(grad.numpy(), q - dp.posterior(A, z), atol=1e-10)


# ------------------------------------------------------------------ T3
@pytest.mark.parametrize("case", range(len(TOY_CASES)))
@pytest.mark.parametrize("r", [0, 1, 2, 3])
def test_t3_counter_accepts_ball(case, r):
    alphabet, T, sat = TOY_CASES[case]
    A = dp.from_traces(sat, alphabet)
    a0 = random.Random(case).choice(BF.all_traces(alphabet, T))
    C = dp.counter(A, a0, r)
    want = {b for b in sat if BF.hamming(a0, b) <= r}
    assert {b for b in BF.all_traces(alphabet, T) if C.accepts(b)} == want


def test_t3_counter_on_spec():
    spec, T = SPEC_CASES[0][1], SPEC_CASES[0][2]
    A = dp.from_spec(spec, T)
    sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
    for a0 in _invalid_traces(sat, BF.EVENTS, T, 5):
        C = dp.counter(A, a0, 2)
        want = {b for b in sat if BF.hamming(a0, b) <= 2}
        assert {b for b in BF.all_traces(BF.EVENTS, T) if C.accepts(b)} == want


# ------------------------------------------------------------------ T5
@pytest.mark.parametrize("case", range(len(TOY_CASES)))
def test_t5_dopt_and_table_toy(case):
    alphabet, T, sat = TOY_CASES[case]
    A = dp.from_traces(sat, alphabet)
    for a in BF.all_traces(alphabet, T):
        assert dp.dopt(A, a) == BF.d_opt(a, sat)
        table = dp.dopt_table(A, a)
        for t in range(T):
            for x, e in enumerate(alphabet):
                assert table[t][x] == BF.d_opt(BF.replace(a, t, e), sat)[0]


def test_t5_empty_sat():
    """Radius 0 around an invalid trace leaves nothing to accept."""
    alphabet, T, sat = TOY_CASES[0]
    a0 = _invalid_traces(sat, alphabet, T, 1)[0]
    C = dp.counter(dp.from_traces(sat, alphabet), a0, 0)
    assert dp.log_sat_size(C) == -np.inf
    assert dp.dopt(C, a0) == (None, 0)


@pytest.mark.parametrize("name,spec,T", SPEC_CASES, ids=[c[0] for c in SPEC_CASES])
def test_t5_dopt_equals_min_hamming_repair(name, spec, T):
    A = dp.from_spec(spec, T)
    sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
    for a in _invalid_traces(sat, BF.EVENTS, T, 7):
        _, dist = min_hamming_repair(spec, a)
        assert dp.dopt(A, a) == BF.d_opt(a, sat)
        assert dp.dopt(A, a)[0] == dist


# ------------------------------------------------------------------ T6
@pytest.mark.parametrize("case", range(len(TOY_CASES)))
@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0, 6.0])
def test_t6_e_beta_bounds_and_table(case, beta):
    """Corollary 2.3: beta d_opt - log|Sat| <= E_beta <= beta d_opt; table = enumeration."""
    alphabet, T, sat = TOY_CASES[case]
    A = dp.from_traces(sat, alphabet)
    for a in random.Random(case).sample(BF.all_traces(alphabet, T), 6):
        e = dp.e_beta(A, a, beta)
        d, _ = BF.d_opt(a, sat)
        assert e == pytest.approx(BF.e_beta(a, sat, beta), abs=1e-12)
        assert beta * d - np.log(len(sat)) - 1e-12 <= e <= beta * d + 1e-12
        table = dp.e_beta_table(A, a, beta)
        for t in range(T):
            for x, ev in enumerate(alphabet):
                assert table[t][x] == pytest.approx(BF.e_beta(BF.replace(a, t, ev), sat, beta), abs=1e-12)

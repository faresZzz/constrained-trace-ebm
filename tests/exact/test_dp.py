"""T1, T2, T3, T5, T6 -- `exact/dp.py` (protocol task 4), proved both ways (harness.py).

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
    dp.log_sat_size(A)           log |Sat_T| (-inf when empty)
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
from tests.exact.harness import three_way

TOY_CASES = BF.random_sat_cases(12)
SPEC_CASES = [(name, make(), T) for name, make, T in BF.E0_CASES]


def _q(z):
    return BF.softmax_rows(z.tolist())


def _z(T, n, seed):
    return np.random.default_rng(seed).normal(size=(T, n)) * 1.5


def _invalid(sat, alphabet, T, k, seed=7):
    pool = [a for a in BF.all_traces(alphabet, T) if a not in set(sat)]
    return random.Random(seed).sample(pool, min(k, len(pool)))


def t1_prob_toy(impl):
    """P_q(Sat) and |Sat| equal enumeration on 12 random small automata."""
    dp = impl.dp
    for i, (al, T, sat) in enumerate(TOY_CASES):
        A = dp.from_traces(sat, al)
        assert A.T == T and {a for a in BF.all_traces(al, T) if A.accepts(a)} == set(sat)
        assert dp.log_sat_size(A) == pytest.approx(np.log(len(sat)), abs=1e-12)
        for k in range(3):
            z = _z(T, len(al), 100 * i + k)
            assert np.exp(dp.log_prob_sat(A, z)) == pytest.approx(BF.prob_sat(_q(z), sat, al), abs=1e-12)


def t1_prob_spec(impl):
    """On the 3 specs of control E0: acceptance = oracle, P = soft.py = enumeration."""
    dp = impl.dp
    for i, (_, spec, T) in enumerate(SPEC_CASES):
        A = dp.from_spec(spec, T)
        sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
        assert all(A.accepts(a) == (a in set(sat)) for a in BF.all_traces(BF.EVENTS, T))
        assert dp.log_sat_size(A) == pytest.approx(np.log(len(sat)), abs=1e-12)
        z = _z(T, len(BF.EVENTS), i)
        lp = dp.log_prob_sat(A, z)
        assert lp == pytest.approx(soft.log_satisfaction(spec, torch.tensor(z)).item(), abs=1e-10)
        assert np.exp(lp) == pytest.approx(BF.prob_sat(_q(z), sat, BF.EVENTS), abs=1e-12)


def t2_tables_toy(impl):
    """Theorem 3.2: the conditional table and the posterior equal enumeration."""
    dp = impl.dp
    for i, (al, T, sat) in enumerate(TOY_CASES):
        A = dp.from_traces(sat, al)
        z = _z(T, len(al), i)
        np.testing.assert_allclose(dp.cond_table(A, z), BF.cond_table(_q(z), sat, al), atol=1e-12)
        np.testing.assert_allclose(dp.posterior(A, z), BF.posterior(_q(z), sat, al), atol=1e-12)


def t2_gradient(impl):
    """Theorem 3.2 c: d(-log P)/dz = q - mu, against soft.py's autograd on the E0 specs."""
    dp = impl.dp
    for i, (_, spec, T) in enumerate(SPEC_CASES):
        A = dp.from_spec(spec, T)
        z = _z(T, len(BF.EVENTS), i)
        zt = torch.tensor(z, requires_grad=True)
        (grad,) = torch.autograd.grad(-soft.log_satisfaction(spec, zt), zt)
        np.testing.assert_allclose(grad.numpy(), np.array(_q(z)) - dp.posterior(A, z), atol=1e-10)


def t3_counter_toy(impl):
    """Theorem 4.3 i: the counter accepts exactly the valid traces within r of a0."""
    dp = impl.dp
    for i, (al, T, sat) in enumerate(TOY_CASES):
        A = dp.from_traces(sat, al)
        a0 = random.Random(i).choice(BF.all_traces(al, T))
        for r in range(4):
            C = dp.counter(A, a0, r)
            assert {b for b in BF.all_traces(al, T) if C.accepts(b)} == {b for b in sat if BF.hamming(a0, b) <= r}


def t3_counter_spec(impl):
    dp = impl.dp
    _, spec, T = SPEC_CASES[0]
    A = dp.from_spec(spec, T)
    sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
    for a0 in _invalid(sat, BF.EVENTS, T, 5):
        C = dp.counter(A, a0, 2)
        assert {b for b in BF.all_traces(BF.EVENTS, T) if C.accepts(b)} == {b for b in sat if BF.hamming(a0, b) <= 2}


def t5_dopt_and_table(impl):
    """(d_opt, N_opt) and the neighbour table of d_opt equal enumeration, every trace."""
    dp = impl.dp
    for al, T, sat in TOY_CASES[:6]:
        A = dp.from_traces(sat, al)
        for a in BF.all_traces(al, T):
            assert tuple(dp.dopt(A, a)) == BF.d_opt(a, sat), a
            table = np.asarray(dp.dopt_table(A, a))
            for t in range(T):
                for x, e in enumerate(al):
                    assert table[t][x] == BF.d_opt(BF.replace(a, t, e), sat)[0]


def t5_empty_sat(impl):
    """Radius 0 around an invalid trace leaves nothing to accept."""
    dp = impl.dp
    al, T, sat = TOY_CASES[0]
    a0 = _invalid(sat, al, T, 1)[0]
    C = dp.counter(dp.from_traces(sat, al), a0, 0)
    assert dp.log_sat_size(C) == -np.inf
    assert tuple(dp.dopt(C, a0)) == (None, 0)


def t5_min_hamming_repair(impl):
    """d_opt agrees with the repository's search.min_hamming_repair on the E0 specs."""
    dp = impl.dp
    for _, spec, T in SPEC_CASES:
        A = dp.from_spec(spec, T)
        sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
        for a in _invalid(sat, BF.EVENTS, T, 7):
            assert tuple(dp.dopt(A, a)) == BF.d_opt(a, sat)
            assert dp.dopt(A, a)[0] == min_hamming_repair(spec, a)[1]


def t6_e_beta(impl):
    """Corollary 2.3 bounds, and E_beta and its neighbour table equal enumeration."""
    dp = impl.dp
    for i, (al, T, sat) in enumerate(TOY_CASES[:6]):
        A = dp.from_traces(sat, al)
        for beta in (0.5, 2.0, 6.0):
            for a in random.Random(i).sample(BF.all_traces(al, T), 4):
                e = dp.e_beta(A, a, beta)
                d, _ = BF.d_opt(a, sat)
                assert e == pytest.approx(BF.e_beta(a, sat, beta), abs=1e-12)
                assert beta * d - np.log(len(sat)) - 1e-12 <= e <= beta * d + 1e-12
                table = np.asarray(dp.e_beta_table(A, a, beta))
                for t in range(T):
                    for x, ev in enumerate(al):
                        assert table[t][x] == pytest.approx(BF.e_beta(BF.replace(a, t, ev), sat, beta), abs=1e-12)


CHECKS = {
    "T1_prob_toy": (t1_prob_toy, ["drop_one_trace"]),
    "T1_prob_spec": (t1_prob_spec, ["drop_one_trace"]),
    "T2_tables_toy": (t2_tables_toy, ["posterior_unnormalised"]),
    "T2_gradient": (t2_gradient, ["posterior_unnormalised"]),
    "T3_counter_toy": (t3_counter_toy, ["counter_strict"]),
    "T3_counter_spec": (t3_counter_spec, ["counter_strict"]),
    "T5_dopt_and_table": (t5_dopt_and_table, ["dopt_count_one", "dopt_table_unchanged"]),
    "T5_empty_sat": (t5_empty_sat, ["empty_dopt_zero"]),
    "T5_min_hamming_repair": (t5_min_hamming_repair, ["dopt_count_one"]),
    "T6_e_beta": (t6_e_beta, ["e_beta_hard"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("dp",))

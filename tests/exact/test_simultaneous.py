"""T9 -- `exact/simultaneous.py`, arms U0 to U2 (protocol task 6).

Expected API (automata from `exact/dp.py`, logits numpy [T, n]):

    simultaneous.start(a0, alphabet, beta=6.0, noise=0.0, rng=None)
                                   fuzzy trace centred on a0, plus Gaussian noise
                                   of std `noise` on the logits (U0: 0, U1: 0.1, U2: 1)
    simultaneous.step(A, z)        logits of U(q): every position set to mu_t at
                                   once (theorem 8.2); -inf where mu_t(x) = 0
    simultaneous.descend(A, z0, max_iter=200)
                                   .outcome in {"success", "saddle", "slow"}
                                   (P > 1 - 1e-9; stop with P < 0.99; otherwise),
                                   .p_final, .iterations, .events (final argmax),
                                   .feu (3 per iteration)
"""

import numpy as np
import pytest

from tests.exact import bruteforce as BF

try:
    from constrained_trace_ebm.exact import dp, simultaneous
except ImportError:
    dp = simultaneous = None

RNG = np.random.default_rng(20261115)
TOY_CASES = BF.random_sat_cases(12)


@pytest.fixture(autouse=True)
def _module_written():
    if simultaneous is None:
        pytest.fail("exact/simultaneous.py is not written yet (task 6)")


def _kl(p, q):
    return sum(a * np.log(a / b) for a, b in zip(p, q) if a > 0)


@pytest.mark.parametrize("case", range(len(TOY_CASES)))
def test_t9_ascent_at_least_sum_kl(case):
    """Theorem 8.2: log P(U(q)) - log P(q) >= sum_t KL(mu_t || q_t)."""
    alphabet, T, sat = TOY_CASES[case]
    A = dp.from_traces(sat, alphabet)
    for _ in range(5):
        z = RNG.normal(size=(T, len(alphabet))) * 1.5
        q = BF.softmax_rows(z.tolist())
        mu = BF.posterior(q, sat, alphabet)
        gain = np.log(BF.prob_sat(BF.softmax_rows(np.asarray(simultaneous.step(A, z)).tolist()), sat, alphabet))
        gain -= np.log(BF.prob_sat(q, sat, alphabet))
        assert gain >= sum(_kl(m, qt) for m, qt in zip(mu, q)) - 1e-10


def test_t9_two_doors_saddle_in_one_step():
    """Proposition 8.4 b: Sat = {00, 11}, start centred on 01: one step lands on
    q_1 = q_2 = (1/2, 1/2), P = 1/2, and the descent stays there."""
    al = ("0", "1")
    A = dp.from_traces([("0", "0"), ("1", "1")], al)
    z0 = simultaneous.start(("0", "1"), al, beta=6.0)
    q1 = BF.softmax_rows(np.asarray(simultaneous.step(A, z0)).tolist())
    np.testing.assert_allclose(q1, [[0.5, 0.5], [0.5, 0.5]], atol=1e-12)
    res = simultaneous.descend(A, z0)
    assert res.outcome == "saddle"
    assert res.p_final == pytest.approx(0.5, abs=1e-9)
    assert res.feu == 3 * res.iterations


def test_t9_start_noise():
    al = ("0", "1", "2")
    a0 = ("0", "2", "1")
    z = np.asarray(simultaneous.start(a0, al, beta=6.0))
    np.testing.assert_array_equal(z, BF.centred_logits(a0, al, 6.0))
    rng1, rng2 = np.random.default_rng(3), np.random.default_rng(3)
    za = simultaneous.start(a0, al, beta=6.0, noise=1.0, rng=rng1)
    zb = simultaneous.start(a0, al, beta=6.0, noise=1.0, rng=rng2)
    np.testing.assert_array_equal(za, zb)
    assert not np.array_equal(za, z)

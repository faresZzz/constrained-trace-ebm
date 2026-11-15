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
from tests.exact.harness import three_way

TOY_CASES = BF.random_sat_cases(12)


def _kl(p, q):
    return sum(a * np.log(a / b) for a, b in zip(p, q) if a > 0)


def t9_ascent_sum_kl(impl):
    """Theorem 8.2: log P(U(q)) - log P(q) >= sum_t KL(mu_t || q_t)."""
    for i, (al, T, sat) in enumerate(TOY_CASES):
        A = impl.dp.from_traces(sat, al)
        for k in range(5):
            z = np.random.default_rng(100 * i + k).normal(size=(T, len(al))) * 1.5
            q = BF.softmax_rows(z.tolist())
            mu = BF.posterior(q, sat, al)
            q2 = BF.softmax_rows(np.asarray(impl.simultaneous.step(A, z)).tolist())
            gain = np.log(BF.prob_sat(q2, sat, al)) - np.log(BF.prob_sat(q, sat, al))
            assert gain >= sum(_kl(m, qt) for m, qt in zip(mu, q)) - 1e-10


def t9_two_doors(impl):
    """Proposition 8.4 b: Sat = {00, 11}, start centred on 01: one step lands on
    q_1 = q_2 = (1/2, 1/2), P = 1/2, and the descent stays there; 3 FEU per iteration."""
    al = ("0", "1")
    A = impl.dp.from_traces([("0", "0"), ("1", "1")], al)
    z0 = impl.simultaneous.start(("0", "1"), al, beta=6.0)
    q1 = BF.softmax_rows(np.asarray(impl.simultaneous.step(A, z0)).tolist())
    np.testing.assert_allclose(q1, [[0.5, 0.5], [0.5, 0.5]], atol=1e-12)
    res = impl.simultaneous.descend(A, z0)
    assert res.outcome == "saddle"
    assert res.p_final == pytest.approx(0.5, abs=1e-9)
    assert res.feu == 3 * res.iterations


def t9_start_noise(impl):
    """U0 is the centred fuzzy trace; U1/U2 add seeded noise: same rng seed, same start."""
    sim = impl.simultaneous
    al, a0 = ("0", "1", "2"), ("0", "2", "1")
    z = np.asarray(sim.start(a0, al, beta=6.0))
    np.testing.assert_array_equal(z, BF.centred_logits(a0, al, 6.0))
    za = sim.start(a0, al, beta=6.0, noise=1.0, rng=np.random.default_rng(3))
    zb = sim.start(a0, al, beta=6.0, noise=1.0, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(za, zb)
    assert not np.array_equal(za, z)


CHECKS = {
    "T9_ascent_sum_kl": (t9_ascent_sum_kl, ["step_cond_not_posterior"]),
    "T9_two_doors": (t9_two_doors, ["step_cond_not_posterior", "descend_feu_two"]),
    "T9_start_noise": (t9_start_noise, ["noise_ignored", "noise_unseeded"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("dp", "simultaneous"))

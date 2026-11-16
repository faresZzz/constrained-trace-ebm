"""T16 -- `exact/analysis.py` (protocol task 9, section "Analyses").

Expected API (see the module docstring):

    analysis.trace_metrics(rows, d_opt)     success, optimal, extra, feu, seconds
    analysis.ClusterBoot(labels, B, seed)   .mean(v, mask) -> [B + 1], row 0 observed;
                                            .trace_weights() -> [B + 1, N]
    analysis.interval(arr)                  (observed, lo, hi, undefined draws)
    analysis.reading(obs, lo, hi, sign)     confirmed / contradicted / undecided
    analysis.kept_strata(counts, minimum=20)
    analysis.stratified_diff(boot, y, group, stratum, strata)
    analysis.logit_fit(y, X, w)
    analysis.share(gk, g0, r4), analysis.cost_ratio(target, rates)

Written 16/11 with the module, after the confirmation pass and before any head
figure was read from it; the reading tolerance was added when a 3.5e-17 bound
was found reading "confirmed" on the pilot-tested code (see the journal).
"""

import math

import numpy as np

from tests.exact.harness import three_way


def t16_trace_metrics(impl):
    """Optimal = valid AND at d_opt; extra moves are averaged over the valid repetitions only."""
    rows = [{"valid": True, "hamming": 2, "feu": 300, "seconds": 1.0},
            {"valid": True, "hamming": 3, "feu": 300, "seconds": 2.0},
            {"valid": False, "hamming": 2, "feu": 300, "seconds": 3.0}]
    m = impl.analysis.trace_metrics(rows, 2)
    assert math.isclose(m["success"], 2 / 3) and math.isclose(m["optimal"], 1 / 3), m
    assert math.isclose(m["extra"], 0.5) and m["feu"] == 300 and math.isclose(m["seconds"], 2.0), m


def t16_machine_is_the_unit(impl):
    """Two machines of 50 traces each, one always failing, one always succeeding: drawing
    machines gives an interval from 0 to 1; drawing traces would give about 0.5 +- 0.1."""
    labels = ["A"] * 50 + ["B"] * 50
    v = np.array([0.0] * 50 + [1.0] * 50)
    obs, lo, hi, _ = impl.analysis.interval(impl.analysis.ClusterBoot(labels, 400, 7).mean(v))
    assert obs == 0.5 and lo <= 0.01 and hi >= 0.99, (obs, lo, hi)


def t16_paired_draws(impl):
    """Two arms on the same traces are read on the same draw: an arm better by exactly 0.1
    everywhere gives a difference of 0.1 on every draw."""
    rng = np.random.default_rng(1)
    labels = list(np.repeat(np.arange(8), 5))
    a = rng.random(40)
    boot = impl.analysis.ClusterBoot(labels, 300, 3)
    diff = boot.mean(a + 0.1) - boot.mean(a)
    assert np.allclose(diff, 0.1), (diff.min(), diff.max())


def t16_reading(impl):
    """Confirmed only if the interval excludes 0 in the predicted direction, beyond float noise."""
    r = impl.analysis.reading
    assert r(0.05, 0.01, 0.1, +1) == "confirmed"
    assert r(0.05, 3.5e-17, 0.1, +1) == "undecided"
    assert r(-0.05, -0.1, -0.01, +1) == "contradicted"
    assert r(-0.05, -0.1, -0.01, -1) == "confirmed"
    assert r(0.0, -0.1, 0.1, +1) == "undecided"


def t16_guard(impl):
    """A1 guard: a d_opt leaves the head figure when one group has fewer than 20 traces."""
    k = impl.analysis.kept_strata
    assert k({2: (137, 19), 3: (140, 9)}) == []
    assert k({2: (20, 20), 3: (25, 19)}) == [2]


def t16_stratified_weights(impl):
    """Strata combined with weights n_d / n: (4/16) * 1 + (12/16) * 0.5 = 0.625 (not 0.75)."""
    y = [1, 1, 0, 0] + [0.5] * 6 + [0.0] * 6
    group = [True, True, False, False] + [True] * 6 + [False] * 6
    stratum = [2] * 4 + [3] * 12
    boot = impl.analysis.ClusterBoot([f"m{i}" for i in range(16)], 50, 1)
    out = impl.analysis.stratified_diff(boot, y, np.array(group), np.array(stratum), [2, 3])
    assert math.isclose(out[0], 0.625), out[0]


def t16_logit(impl):
    """The logistic fit recovers exact fractional data, and a weight of 2 equals a duplicated row."""
    x = np.linspace(-2, 2, 30)
    dummy = (np.arange(30) % 2).astype(float)
    X = np.column_stack([np.ones(30), x, dummy])
    y = 1 / (1 + np.exp(-(-1 + 0.7 * x + 0.5 * dummy)))
    beta = impl.analysis.logit_fit(y, X, np.ones(30))
    assert np.allclose(beta, [-1, 0.7, 0.5], atol=1e-6), beta
    yb = np.clip(y + 0.3 * np.sin(7 * x), 0, 1)
    w = np.where(np.arange(30) < 10, 2.0, 1.0)
    dup = np.r_[np.arange(30), np.arange(10)]
    assert np.allclose(impl.analysis.logit_fit(yb, X, w), impl.analysis.logit_fit(yb[dup], X[dup], np.ones(40)),
                       atol=1e-6)


def t16_share_and_cost(impl):
    """Share of a corrected choice = (Gk - G0) / (R4 - G0); the cost ratio is the smallest
    budget reaching the rounding, else '>16' without extrapolation."""
    assert math.isclose(float(impl.analysis.share(0.5, 0.2, 0.8)), 0.5)
    assert impl.analysis.cost_ratio(0.9, {1: 0.5, 4: 0.95, 16: 1.0}) == 4
    assert impl.analysis.cost_ratio(1.0, {1: 0.1, 4: 0.2, 16: 0.3}) == ">16"


CHECKS = {
    "T16_trace_metrics": (t16_trace_metrics, ["optimal_ignores_validity"]),
    "T16_machine_is_the_unit": (t16_machine_is_the_unit, ["boot_by_trace"]),
    "T16_paired_draws": (t16_paired_draws, ["boot_unpaired"]),
    "T16_reading": (t16_reading, ["reading_no_tolerance", "reading_ignores_sign"]),
    "T16_guard": (t16_guard, ["guard_needs_more_than_20"]),
    "T16_stratified_weights": (t16_stratified_weights, ["strata_unweighted"]),
    "T16_logit": (t16_logit, ["logit_ignores_weights", "logit_is_linear"]),
    "T16_share_and_cost": (t16_share_and_cost, ["share_over_r4", "cost_largest_m"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("analysis",))

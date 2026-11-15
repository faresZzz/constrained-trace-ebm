"""The enumeration reference agrees with the repository's ground truth.

These certify the yardstick (control E0 of milestone -1), so that a later
disagreement points at the new code, not at the reference. Each check runs on
the true ingredient (must pass) and on a broken one (must raise
AssertionError), as every test here must (project rule 31).
"""

import math

import pytest
import torch

from constrained_trace_ebm import fsm as FS
from constrained_trace_ebm import monitors, soft
from tests.exact import bruteforce as BF


def _product_accepts(spec, monitor, a, use_monitor=True):
    """Product automaton FSM x monitor (hypothesis H0 of milestone -1)."""
    s, m = spec.fsm.initial, monitor.initial
    for ev in a:
        tgt = spec.fsm.transitions.get((s, ev))
        if tgt is None:
            return False
        m, s = monitor.delta[m][s][BF.EVENTS.index(ev)], tgt
    return m != monitors.REJECT or not use_monitor


def check_oracle_is_product(product):
    for _, make, T in BF.E0_CASES:
        spec = make()
        mon = monitors.compile_monitor(spec)
        valid = BF.spec_valid(spec)
        for a in BF.all_traces(BF.EVENTS, T):
            assert valid(a) == product(spec, mon, a), a


def check_brute_prob_is_soft(prob_sat):
    gen = torch.Generator().manual_seed(20261115)
    for _, make, T in BF.E0_CASES:
        spec = make()
        sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
        for _ in range(3):
            z = torch.randn(T, len(BF.EVENTS), dtype=torch.float64, generator=gen) * 1.5
            q = torch.softmax(z, -1).tolist()
            assert soft.log_satisfaction(spec, z).exp().item() == pytest.approx(prob_sat(q, sat, BF.EVENTS), abs=1e-10)


def check_cond_table_total_probability(cond_table):
    """sum_x q_t(x) P(Sat | a_t = x) = P(Sat) at every step."""
    spec = FS.handshake(k=2)
    sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, 4)
    z = torch.randn(4, len(BF.EVENTS), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    q = torch.softmax(z, -1).tolist()
    p = BF.prob_sat(q, sat, BF.EVENTS)
    for t, row in enumerate(cond_table(q, sat, BF.EVENTS)):
        assert sum(qx * c for qx, c in zip(q[t], row)) == pytest.approx(p, abs=1e-12)


def check_toy_counts(toy_valid):
    """The protocol's toy machine: 729 traces, 44 valid, d_opt = 1, 2, 3 on 275, 349, 61."""
    traces = BF.all_traces(BF.TOY_EVENTS, BF.TOY_T)
    sat = [a for a in traces if toy_valid(a)]
    assert len(traces) == 729 and len(sat) == 44
    counts = {}
    for a in traces:
        if a not in set(sat):
            d = BF.d_opt(a, sat)[0]
            counts[d] = counts.get(d, 0) + 1
    assert counts == {1: 275, 2: 349, 3: 61}


def check_dopt_counterexample(d_opt):
    """Sat = {001, 110, 111}, a0 = 000: d_opt = 1 with a single optimal repair."""
    sat = [tuple(s) for s in ("001", "110", "111")]
    assert d_opt(tuple("000"), sat) == (1, 1)
    assert d_opt(tuple("110"), sat) == (0, 1)


def _toy_deadline_3(a):
    """Broken toy machine: ack allowed 3 events after req instead of 2."""
    s, p = "idle", None
    for x in a:
        if s == "idle":
            if x == "ack":
                return False
            if x == "req":
                s, p = "busy", 0
        elif x == "req":
            return False
        elif x == "ack":
            s, p = "idle", None
        else:
            p += 1
            if p >= 3:
                return False
    return True


CASES = {
    "oracle_is_product": (check_oracle_is_product, _product_accepts,
                          lambda spec, mon, a: _product_accepts(spec, mon, a, use_monitor=False)),
    "brute_prob_is_soft": (check_brute_prob_is_soft, BF.prob_sat,
                           lambda q, sat, al: BF.prob_sat(q, sat[:-1], al)),
    "cond_table_total_probability": (check_cond_table_total_probability, BF.cond_table,
                                     lambda q, sat, al: BF.posterior(q, sat, al)),
    "toy_counts": (check_toy_counts, BF.toy_valid, _toy_deadline_3),
    "dopt_counterexample": (check_dopt_counterexample, BF.d_opt,
                            lambda a, sat: (min(BF.hamming(a, b) for b in sat), 1 + (a == tuple("110")))),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_reference_passes(name):
    check, good, _ = CASES[name]
    check(good)


@pytest.mark.parametrize("name", sorted(CASES))
def test_broken_fails(name):
    check, _, bad = CASES[name]
    with pytest.raises(AssertionError):
        check(bad)

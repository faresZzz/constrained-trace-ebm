"""The enumeration reference agrees with the repository's ground truth.

These tests pass before any `exact` module exists: they certify the yardstick
(control E0 of milestone -1), so that a later disagreement points at the new
code, not at the reference.
"""

import itertools

import pytest
import torch

from constrained_trace_ebm import fsm as FS
from constrained_trace_ebm import monitors, soft
from tests.exact import bruteforce as BF


def _product_accepts(spec, monitor, a):
    """Product automaton FSM x monitor (hypothesis H0 of milestone -1)."""
    s, m = spec.fsm.initial, monitor.initial
    for ev in a:
        tgt = spec.fsm.transitions.get((s, ev))
        if tgt is None:
            return False
        m, s = monitor.delta[m][s][BF.EVENTS.index(ev)], tgt
    return m != monitors.REJECT


def test_e0_trace_count():
    assert sum(len(BF.EVENTS) ** T for _, _, T in BF.E0_CASES) == 10_368


@pytest.mark.parametrize("name,make,T", BF.E0_CASES, ids=[c[0] for c in BF.E0_CASES])
def test_oracle_equals_product_automaton(name, make, T):
    spec = make()
    monitor = monitors.compile_monitor(spec)
    valid = BF.spec_valid(spec)
    for a in BF.all_traces(BF.EVENTS, T):
        assert valid(a) == _product_accepts(spec, monitor, a), a


@pytest.mark.parametrize("name,make,T", BF.E0_CASES, ids=[c[0] for c in BF.E0_CASES])
def test_brute_prob_equals_soft(name, make, T):
    spec = make()
    sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)
    gen = torch.Generator().manual_seed(20261115)
    for _ in range(5):
        z = torch.randn(T, len(BF.EVENTS), dtype=torch.float64, generator=gen) * 1.5
        q = torch.softmax(z, -1).tolist()
        p_soft = soft.log_satisfaction(spec, z).exp().item()
        assert p_soft == pytest.approx(BF.prob_sat(q, sat, BF.EVENTS), abs=1e-10)


def test_cond_table_is_consistent():
    """sum_x q_t(x) P(Sat | a_t = x) = P(Sat) at every step (law of total probability)."""
    spec = FS.handshake(k=2)
    sat = BF.sat_set(BF.spec_valid(spec), BF.EVENTS, 4)
    z = torch.randn(4, len(BF.EVENTS), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    q = torch.softmax(z, -1).tolist()
    p = BF.prob_sat(q, sat, BF.EVENTS)
    for t, row in enumerate(BF.cond_table(q, sat, BF.EVENTS)):
        assert sum(qx * c for qx, c in zip(q[t], row)) == pytest.approx(p, abs=1e-12)


def test_toy_machine_counts():
    """The protocol's toy machine: 729 traces, 44 valid (fil C enumeration)."""
    traces = BF.all_traces(BF.TOY_EVENTS, BF.TOY_T)
    assert len(traces) == 729
    assert len([a for a in traces if BF.toy_valid(a)]) == 44


def test_dopt_on_tiny_counterexample():
    """Sat = {001, 110, 111}, a0 = 000: d_opt = 1, a single optimal repair."""
    sat = [tuple(s) for s in ("001", "110", "111")]
    assert BF.d_opt(tuple("000"), sat) == (1, 1)
    assert sorted(BF.neighbours(tuple("000"), "01")) == [tuple(s) for s in ("001", "010", "100")]

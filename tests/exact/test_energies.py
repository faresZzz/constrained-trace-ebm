"""T7, T8 -- `exact/energies.py` (protocol task 5).

Expected API:

    energies.spec_stepper(spec)          (initial, step): step(state, event) is the
                                         next (FSM state, monitor state), or None when
                                         the event is refused (undefined transition
                                         or monitor -> REJECT)
    energies.e_conf(stepper, a)          number of refused events, each skipped
    energies.e_conf_table(stepper, a, alphabet)
                                         [T, n]: E_conf of a with a_t replaced by x
    energies.greedy_descent(table_fn, a0, alphabet, is_valid, max_steps=None)
                                         moves to the lowest neighbour (ties: leftmost
                                         position, then smallest event index); stops
                                         at the first valid trace. Returns .path
                                         (a0 first) and .outcome in {"valid",
                                         "valley", "out_of_steps"}; max_steps
                                         defaults to T. table_fn(a) is a [T, n]
                                         table such as dp.dopt_table(A, a).
"""

import random

import numpy as np
import pytest

from tests.exact import bruteforce as BF

try:
    from constrained_trace_ebm.exact import dp, energies
except ImportError:
    dp = energies = None

TOY_CASES = BF.random_sat_cases(12)
TOY_STEPPER = (BF.TOY_INITIAL, BF.toy_step)


@pytest.fixture(autouse=True)
def _module_written():
    if energies is None:
        pytest.fail("exact/energies.py is not written yet (task 5)")


def _changed(a, alphabet):
    """(t, x) pairs of the one-event neighbours."""
    return [(t, x) for t in range(len(a)) for x, e in enumerate(alphabet) if e != a[t]]


# ------------------------------------------------------------------ T7
def test_t7_greedy_on_dopt_takes_exactly_dopt_steps():
    """Theorem 5.3: no spurious valley on the d_opt landscape."""
    cases = [(dp.from_traces(sat, al), al, T, sat) for al, T, sat in TOY_CASES]
    for _, make, T in BF.E0_CASES[:1]:
        spec = make()
        cases.append((dp.from_spec(spec, T), BF.EVENTS, T, BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)))
    for i, (A, al, T, sat) in enumerate(cases):
        pool = [a for a in BF.all_traces(al, T) if a not in set(sat)]
        for a0 in random.Random(i).sample(pool, min(8, len(pool))):
            d, _ = BF.d_opt(a0, sat)
            res = energies.greedy_descent(lambda a: dp.dopt_table(A, a), a0, al, A.accepts)
            assert res.outcome == "valid" and len(res.path) == d + 1, a0


def test_t7_cube_valley_depends_on_beta():
    """Proposition 5.5: Sat = {100, 010, 001}; 000 is a strict valley of E_beta at
    beta = 0.5 < log 2, and no invalid trace is a valley at beta = 2."""
    al = ("0", "1")
    sat = [tuple(s) for s in ("100", "010", "001")]
    A = dp.from_traces(sat, al)
    a = tuple("000")
    table = np.asarray(dp.e_beta_table(A, a, 0.5))
    assert min(table[t][x] for t, x in _changed(a, al)) > dp.e_beta(A, a, 0.5)
    res = energies.greedy_descent(lambda b: dp.e_beta_table(A, b, 0.5), a, al, A.accepts)
    assert res.outcome == "valley" and list(res.path) == [a]
    for b in BF.all_traces(al, 3):
        if b in set(sat):
            continue
        tb = np.asarray(dp.e_beta_table(A, b, 2.0))
        assert min(tb[t][x] for t, x in _changed(b, al)) < dp.e_beta(A, b, 2.0), b


# ------------------------------------------------------------------ T8
@pytest.mark.parametrize("name,make,T", BF.E0_CASES, ids=[c[0] for c in BF.E0_CASES])
def test_t8_e_conf_zero_iff_valid(name, make, T):
    spec = make()
    stepper = energies.spec_stepper(spec)
    valid = BF.spec_valid(spec)
    for a in BF.all_traces(BF.EVENTS, T):
        assert (energies.e_conf(stepper, a) == 0) == valid(a), a


def test_t8_toy_machine_plateaus():
    """Toy machine: E_conf = 0 iff valid; 8 plateaus, no strict valley."""
    al = BF.TOY_EVENTS
    traces = BF.all_traces(al, BF.TOY_T)
    assert all((energies.e_conf(TOY_STEPPER, a) == 0) == BF.toy_valid(a) for a in traces)
    plateaus = strict = 0
    for a in traces:
        if BF.toy_valid(a):
            continue
        e = energies.e_conf(TOY_STEPPER, a)
        table = np.asarray(energies.e_conf_table(TOY_STEPPER, a, al))
        for t, x in _changed(a, al):
            assert table[t][x] == energies.e_conf(TOY_STEPPER, BF.replace(a, t, al[x]))
        others = [table[t][x] for t, x in _changed(a, al)]
        plateaus += min(others) >= e
        strict += min(others) > e
    assert (plateaus, strict) == (8, 0)

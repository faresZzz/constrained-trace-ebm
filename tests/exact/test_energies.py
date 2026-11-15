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

from tests.exact import bruteforce as BF
from tests.exact.harness import three_way

TOY_CASES = BF.random_sat_cases(12)
TOY_STEPPER = (BF.TOY_INITIAL, BF.toy_step)


def _changed(a, alphabet):
    """(t, x) pairs of the one-event neighbours."""
    return [(t, x) for t in range(len(a)) for x, e in enumerate(alphabet) if e != a[t]]


def t7_greedy_dopt(impl):
    """Theorem 5.3: on d_opt the greedy descent reaches Sat in exactly d_opt steps."""
    dp, en = impl.dp, impl.energies
    cases = [(dp.from_traces(sat, al), al, T, sat) for al, T, sat in TOY_CASES]
    _, make, T = BF.E0_CASES[0]
    spec = make()
    cases.append((dp.from_spec(spec, T), BF.EVENTS, T, BF.sat_set(BF.spec_valid(spec), BF.EVENTS, T)))
    for i, (A, al, T, sat) in enumerate(cases):
        pool = [a for a in BF.all_traces(al, T) if a not in set(sat)]
        for a0 in random.Random(i).sample(pool, min(8, len(pool))):
            d, _ = BF.d_opt(a0, sat)
            res = en.greedy_descent(lambda a: dp.dopt_table(A, a), a0, al, A.accepts)
            assert res.outcome == "valid" and len(res.path) == d + 1, a0
            assert tuple(res.path[-1]) in set(sat)


def t7_cube_valley(impl):
    """Proposition 5.5: Sat = {100, 010, 001}; 000 is a strict valley of E_beta at
    beta = 0.5 < log 2, and no invalid trace is a valley at beta = 2."""
    dp, en = impl.dp, impl.energies
    al = ("0", "1")
    sat = [tuple(s) for s in ("100", "010", "001")]
    A = dp.from_traces(sat, al)
    a = tuple("000")
    table = np.asarray(dp.e_beta_table(A, a, 0.5))
    assert min(table[t][x] for t, x in _changed(a, al)) > dp.e_beta(A, a, 0.5)
    res = en.greedy_descent(lambda b: dp.e_beta_table(A, b, 0.5), a, al, A.accepts)
    assert res.outcome == "valley" and [tuple(p) for p in res.path] == [a]
    for b in BF.all_traces(al, 3):
        if b not in set(sat):
            tb = np.asarray(dp.e_beta_table(A, b, 2.0))
            assert min(tb[t][x] for t, x in _changed(b, al)) < dp.e_beta(A, b, 2.0), b


def t8_e_conf_zero_iff_valid(impl):
    """E_conf = 0 exactly on the oracle-valid traces: all 10 368 traces of control E0."""
    en = impl.energies
    for _, make, T in BF.E0_CASES:
        spec = make()
        stepper = en.spec_stepper(spec)
        valid = BF.spec_valid(spec)
        for a in BF.all_traces(BF.EVENTS, T):
            assert (en.e_conf(stepper, a) == 0) == valid(a), a


def t8_toy_plateaus(impl):
    """Toy machine: E_conf = 0 iff valid; its table equals direct evaluation;
    8 plateaus and no strict valley (protocol, energy map)."""
    en = impl.energies
    al = BF.TOY_EVENTS
    plateaus = strict = 0
    for a in BF.all_traces(al, BF.TOY_T):
        e = en.e_conf(TOY_STEPPER, a)
        assert (e == 0) == BF.toy_valid(a), a
        if e == 0:
            continue
        table = np.asarray(en.e_conf_table(TOY_STEPPER, a, al))
        others = []
        for t, x in _changed(a, al):
            assert table[t][x] == en.e_conf(TOY_STEPPER, BF.replace(a, t, al[x]))
            others.append(table[t][x])
        plateaus += min(others) >= e
        strict += min(others) > e
    assert (plateaus, strict) == (8, 0)


CHECKS = {
    "T7_greedy_dopt": (t7_greedy_dopt, ["greedy_no_valid_stop", "dopt_table_unchanged"]),
    "T7_cube_valley": (t7_cube_valley, ["valley_reported_valid", "e_beta_hard"]),
    "T8_e_conf_zero_iff_valid": (t8_e_conf_zero_iff_valid, ["e_conf_fsm_only"]),
    "T8_toy_plateaus": (t8_toy_plateaus, ["e_conf_stop_at_first"]),
}

test_real, test_reference_passes, test_mutant_fails = three_way(CHECKS, needs=("dp", "energies"))

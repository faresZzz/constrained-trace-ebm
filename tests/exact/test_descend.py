"""Milestone 2 instruments: seeded checks run on real and defective versions.

Mutants live here, leaving every pre-existing test and expectation unchanged.
The dead-round mutant is rejected by the measured rate: counting dead rounds
cannot break the Boolean failure equivalence once an earlier dead end exists.
"""

from collections import Counter, defaultdict
from dataclasses import replace
import importlib.util
import itertools
import math
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import binom
import torch

from constrained_trace_ebm import option_e as E
from constrained_trace_ebm.exact import descend as D, dp, energies, rounding
from constrained_trace_ebm.fsm import EVENTS, FSM, Spec
from constrained_trace_ebm.properties import Never, RespondWithin
from tests.exact import bruteforce as BF

_spec = importlib.util.spec_from_file_location('jalon2_step1', Path(__file__).resolve().parents[2] / 'scripts/jalon2_step1.py')
STEP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(STEP)


def table_from_energy(A, energy):
    return lambda a: np.array([[energy(a[:t] + (e,) + a[t + 1:]) for e in A.alphabet] for t in range(A.T)])


def cases():
    for alphabet, T, sat in BF.random_sat_cases(6, seed=20261124):
        A = dp.from_traces(sat, alphabet)
        for a in itertools.product(alphabet, repeat=T):
            if a not in sat:
                yield A, sat, a


def missing_mismatch(A, a):
    F, _, B = dp._min_passes(A, dp._mismatch(A, a))
    return np.stack([(F[t][:, None] + B[t + 1][A.delta[t]]).min(axis=0) for t in range(A.T)])


def check_classes(table_fn):
    seen = set()
    for A, sat, a in cases():
        d = BF.d_opt(a, sat)[0]
        table = table_fn(A, a)
        for t in range(A.T):
            for x, e in enumerate(A.alphabet):
                b = a[:t] + (e,) + a[t + 1:]
                brute = BF.d_opt(b, sat)[0]
                assert table[t, x] == brute
                seen.add(brute - d)
    assert seen == {-1, 0, 1}


def test_classes_real():
    check_classes(dp.dopt_table)


def test_classes_missing_mismatch_mutant():
    with pytest.raises(AssertionError):
        check_classes(missing_mismatch)


def check_exact_solver(factory):
    for A, sat, a in cases():
        result = D.descend(factory(A), A, a)
        assert result.optimal_success and result.success
        assert len(result.path) - 1 == BF.d_opt(a, sat)[0]
        assert result.dead_end_count == result.valley_count == 0
        assert result.first_dead_end is None
        assert all(r.neighbour_class == 'useful' and r.end == 'keep-alive' for r in result.rounds)
        reference = energies.greedy_descent(factory(A), a, A.alphabet, A.accepts)
        assert (result.path, result.outcome) == (reference.path, reference.outcome)
        assert result.evaluations == 1 + A.T * (len(A.alphabet) - 1) * len(result.rounds)
        rates = D.exact_path_rates(factory(A), A, a)
        assert rates['useful'] == result.d0 and rates['dead_end_rate'] == 0


def test_statement1_exact_and_budgets():
    check_exact_solver(D.exact_table)
    A = dp.from_traces([tuple('111')], ('0', '1'))
    for R in range(5):
        result = D.descend(D.exact_table(A), A, tuple('000'), R)
        assert result.success == (R >= 3)
    valid = D.descend(D.exact_table(A), A, tuple('111'))
    assert valid.optimal_success and valid.evaluations == 1 and not valid.rounds
    assert D.exact_path_rates(D.exact_table(A), A, tuple('111'))['dead_end_rate'] is None


def test_statement1_judge_mutant_and_statement4_exactly():
    with pytest.raises(AssertionError):
        check_exact_solver(D.judge_table)
    distances = set()
    for A, sat, a in cases():
        result = D.descend(D.judge_table(A), A, a)
        distances.add(result.d0)
        assert result.success == result.optimal_success == (result.d0 == 1)
        assert result.valley_count == int(result.d0 > 1)
    assert {1, 2} <= distances


@pytest.fixture(scope='module')
def random_frequency():
    A = dp.from_traces([tuple('111')], ('0', '1'))
    rng, trials = random.Random(20261124), 15000
    hits = sum(A.accepts(D.random_descent(A, tuple('000'), rng)[-1]) for _ in range(trials))
    return A, trials, hits


def check_frequency(formula, experiment):
    A, trials, hits = experiment
    p = formula(A, tuple('000'))
    lo, hi = binom.interval(.99, trials, p)
    assert lo <= hits <= hi, (hits, lo, hi)


def test_statement3_real(random_frequency):
    check_frequency(D.random_success_probability, random_frequency)


def test_statement3_missing_factorial_mutant(random_frequency):
    def wrong(A, a):
        d, count = dp.dopt(A, a)
        return count / (A.T * (len(A.alphabet) - 1)) ** d
    with pytest.raises(AssertionError):
        check_frequency(wrong, random_frequency)


def check_joint(blind=False, joint=D.j_rep):
    A = dp.from_traces([tuple('11')], ('0', '1'))
    B = dp.from_traces([tuple('00')], ('0', '1'))
    a = tuple('01')
    assert STEP.pair_condition(A, B, a)
    runs = []
    for field in ('trigger', 'response'):
        s = D.descend(D.exact_table(A), A, a)
        swapped = D.descend(D.exact_table(A if blind else B), B, a)
        runs.append(dict(field=field, optimal_s=s.optimal_success, optimal_swapped=swapped.optimal_success))
    assert joint(runs) == {'trigger': 1.0, 'response': 1.0}


def test_statement5_joint_real():
    check_joint()
    assert D.j_rep([]) == {'trigger': None, 'response': None}


def test_statement5_blind_mutant():
    with pytest.raises(AssertionError):
        check_joint(blind=True)
    A = dp.from_traces([tuple('11')], ('0', '1'))
    B = dp.from_traces([tuple('00')], ('0', '1'))
    runs = [dict(field=f, optimal_s=D.descend(D.exact_table(A), A, tuple('01')).optimal_success,
                 optimal_swapped=D.descend(D.exact_table(A), B, tuple('01')).optimal_success)
            for f in ('trigger', 'response')]
    assert D.j_rep(runs) == {'trigger': 0.0, 'response': 0.0}


def test_joint_marginals_mutant():
    rows = [dict(field=f, optimal_s=True, optimal_swapped=False) for f in ('trigger', 'response')]
    def check(fn):
        assert fn(rows) == {'trigger': 0.0, 'response': 0.0}
    check(D.j_rep)
    def wrong(rs):
        return {f: np.mean([r[k] for r in rs if r['field'] == f for k in ('optimal_s', 'optimal_swapped')])
                for f in ('trigger', 'response')}
    with pytest.raises(AssertionError):
        check(wrong)


def check_round(solver):
    for A, sat, a in list(cases())[::7]:
        for beta in (6., rounding.beta_star(A)):
            actual = solver(D.neg_log_p_torch(A), A, a, beta)
            expected = rounding.round_mu(A, a, beta)
            assert actual.events == expected.events
            assert actual.first_validity_dead_end == expected.first_dead_end
            assert actual.evaluations == 3 * A.T
            assert actual.success
            if beta == rounding.beta_star(A):
                assert actual.optimal_success and actual.first_optimality_dead_end is None
            # Definition 2: independently enumerate completions of every prefix.
            for t, value in enumerate(actual.d_history):
                choices = [b for b in sat if b[:t] == actual.events[:t]]
                brute = min((BF.hamming(a, b) for b in choices), default=math.inf)
                assert value == brute


def no_q_factor(energy, A, a0, beta):
    base = torch.tensor(np.exp(rounding._centred(A, a0, beta)), dtype=torch.float64)
    events = []
    for t in range(A.T):
        q = base.clone().requires_grad_(True)
        e = energy(q)
        g, = torch.autograd.grad(e, q, grad_outputs=torch.ones_like(e))
        score = -g[t].detach().numpy()
        tied = np.flatnonzero(score >= score.max() * (1 - rounding._TIE))
        keep = A.index[a0[t]]
        x = keep if keep in tied else tied[0]
        events.append(A.alphabet[x])
        base[t] = 0
        base[t, x] = 1
    return SimpleNamespace(events=tuple(events))


def test_solver_b_real():
    check_round(D.round_grad)
    # Reuse the proposition 4.5 counterexample explicitly, in both directions.
    A = dp.from_traces([tuple(s) for s in ('001', '110', '111')], ('0', '1'))
    assert BF.hamming(tuple('000'), D.round_grad(D.neg_log_p_torch(A), A, tuple('000'), 6).events) == 1
    assert BF.hamming(tuple('000'), no_q_factor(D.neg_log_p_torch(A), A, tuple('000'), 6).events) == 2


def test_solver_b_no_q_mutant():
    def check(solver):
        A = dp.from_traces([tuple(s) for s in ('001', '110', '111')], ('0', '1'))
        assert solver(D.neg_log_p_torch(A), A, tuple('000'), 6).events == tuple('001')
    check(D.round_grad)
    with pytest.raises(AssertionError):
        check(no_q_factor)


def test_polynomial_extension_and_nonexact_energy():
    A = dp.from_traces([tuple('01'), tuple('11')], ('0', '1'))
    q = torch.tensor([[.2, .9], [.7, .8]], dtype=torch.float64, requires_grad=True)
    energy = D.neg_log_p_torch(A)
    assert energy(q).item() == pytest.approx(-math.log((.2 + .9) * .8))
    assert torch.autograd.gradcheck(energy, (q,))
    # A hand energy forces a dead prefix: D must rise and become infinite.
    def wrong(q):
        return -q[:, 0].mean()
    result = D.round_grad(wrong, A, tuple('00'), 6)
    assert not result.success
    assert result.first_optimality_dead_end == result.first_validity_dead_end == 1
    assert math.isinf(result.d_history[-1])


def check_h5(solver):
    rng = random.Random(725)
    for A, sat, a in list(cases())[::4]:
        random_values = {b: rng.random() for b in itertools.product(A.alphabet, repeat=A.T)}
        functions = [D.exact_table(A), D.judge_table(A), table_from_energy(A, random_values.__getitem__),
                     table_from_energy(A, lambda a: 1)]
        for fn in functions:
            for R in (BF.d_opt(a, sat)[0], A.T):
                r = solver(fn, A, a, R)
                assert (r.dead_end_count + r.valley_count > 0) == (not r.success)
                live = [x for x in r.rounds if x.live]
                assert r.live_rounds == len(live)
                assert r.dead_end_count == sum(x.end == 'dead end' for x in live)
                assert r.valley_count == sum(x.end == 'valley' for x in live)


def test_h5_real():
    check_h5(D.descend)


def dead_round_counter(fn, A, a, R):
    r = D.descend(fn, A, a, R)
    return replace(r, live_rounds=len(r.rounds),
                   dead_end_count=sum(x.end == 'dead end' for x in r.rounds),
                   valley_count=sum(x.end == 'valley' for x in r.rounds))


def test_h5_dead_round_mutant():
    A = dp.from_traces([tuple('11')], ('0', '1'))
    values = {tuple('01'): 3, tuple('00'): 2, tuple('10'): 1, tuple('11'): 4}
    fn = table_from_energy(A, values.__getitem__)
    r = D.descend(fn, A, tuple('01'), R=2)
    assert r.first_dead_end == 0 and r.dead_end_count == 1 and r.live_rounds == 1
    assert r.valley_count == 0 and len(r.rounds) == 2
    def check(solver):
        r = solver(fn, A, tuple('01'), 2)
        assert (r.dead_end_count, r.valley_count, r.live_rounds) == (1, 0, 1)
    check(D.descend)
    with pytest.raises(AssertionError):
        check(dead_round_counter)
    # A real contradiction in the brief: the Boolean equivalence still holds.
    bad = dead_round_counter(fn, A, tuple('01'), 2)
    assert (bad.dead_end_count + bad.valley_count > 0) == (not bad.success)


def small_spec(k=4):
    fsm = FSM(n_states=1, initial=0, transitions={(0, e): 0 for e in EVENTS}, labels={0: frozenset({'idle'})})
    return Spec(fsm, (Never(frozenset({'error'})), RespondWithin('req0', 'grant0', k)))


def check_h0(builder):
    for k in range(4, 13):
        spec = small_spec(k)
        counts = dict(checked=0, disagreements=0, examples=[])
        STEP.h0_check(spec, builder(spec, 5), itertools.product(EVENTS, repeat=5), counts)
        # Deadlines > 5 still need a boundary check where the obligation expires.
        a = ('req0',) + ('tick',) * (k - 1)
        STEP.h0_check(spec, builder(spec, k), [a], counts)
        assert counts['disagreements'] == 0


def test_h0_real():
    check_h0(dp.from_spec)


def test_h0_shifted_deadline_mutant():
    def wrong(spec, T):
        prop, others = E.split_rule(spec)
        shifted = replace(spec, properties=(*others, replace(prop, k=prop.k - 1)))
        return dp.from_spec(shifted, T)
    with pytest.raises(AssertionError):
        check_h0(wrong)


def test_guard_real_and_mutant(tmp_path):
    guard = STEP.GuardedCorpus(tmp_path)
    def check(g):
        for split in ('test_structural', 'train', 'other'):
            with pytest.raises(PermissionError):
                g.for_split(split)
    check(guard)
    class Leaky:
        def for_split(self, split):
            return [], []
    # pytest.raises uses Failed (not AssertionError) when permission is absent;
    # use an ordinary assertion for the seeded mutant contract.
    def rejects(g):
        try:
            g.for_split('test_structural')
        except PermissionError:
            return
        assert False, 'guard admitted structural-test access'
    rejects(guard)
    with pytest.raises(AssertionError):
        rejects(Leaky())


def check_registry_filter(distances):
    # Two edits of a valid source, but only one edit is needed to reach Sat.
    A = dp.from_traces([tuple('00'), tuple('11')], ('0', '1'))
    a, k = tuple('01'), 2
    kept = distances(A, a) == k
    assert not kept


def test_registry_distance_filter_and_mutant():
    check_registry_filter(lambda A, a: dp.dopt(A, a)[0])
    with pytest.raises(AssertionError):
        check_registry_filter(lambda A, a: 2)


def test_batch_pass_and_registry_real():
    for alphabet, T, sat in BF.random_sat_cases(5, seed=937, alphabet=EVENTS, T_range=(2, 3)):
        A = dp.from_traces(sat, alphabet)
        all_events = list(itertools.product(alphabet, repeat=T))
        labels = [[alphabet.index(e) for e in a] for a in all_events]
        distances, tables = STEP.batch_distances(A, labels, tables=True)
        for i, a in enumerate(all_events):
            assert distances[i] == dp.dopt(A, a)[0] == BF.d_opt(a, sat)[0]
            np.testing.assert_array_equal(tables[i], dp.dopt_table(A, a))
    spec = small_spec(4)
    sid = 'rule'
    sources = [dict(rule_id=sid, events=['tick'] * 22)]
    registry, cell = STEP.draw_cell('machine', 2, 22, sources, {sid: spec}, draws=150)
    assert registry and cell['draws'] == 150
    for row in registry:
        assert dp.dopt(dp.from_spec(spec, 22), row['events'])[0] == row['k'] == 2
        assert row['half'] == STEP.half(row['id'])
    assert STEP.draw_cell('machine', 2, 22, sources, {sid: spec}, draws=150) == (registry, cell)
    pairs, counts = STEP.pair_registry(registry, {sid: spec})
    swapped = {planning_id(s): s for f in ('trigger', 'response') for s in STEP.swapped_specs(spec, f)}
    for pair in pairs:
        row = next(r for r in registry if r['id'] == pair['trace_id'])
        assert STEP.pair_condition(dp.from_spec(spec, 22), dp.from_spec(swapped[pair['swapped_rule_id']], 22), row['events'])
    # Pair rejection check independent of whether this source has eligible pairs.
    A = dp.from_traces([tuple('11')], ('0', '1'))
    assert not STEP.pair_condition(A, A, tuple('00'))
    assert sum(c['pairs'] for c in counts.values()) == len(pairs)
    assert {STEP.half(str(i)) for i in range(100)} == {'X', 'Y'}


def planning_id(spec):
    return STEP.planning_hash(spec)


def test_pair_intersection_mutant():
    A = dp.from_traces([tuple('11')], ('0', '1'))
    def check(predicate):
        assert not predicate(A, A, tuple('00'))
    check(STEP.pair_condition)
    with pytest.raises(AssertionError):
        check(lambda A, B, a: dp.dopt(B, a)[0] <= 5)


def test_registry_kept_shorter_distance_mutant():
    spec = small_spec(4)
    sources = [dict(rule_id='rule', events=['tick'] * 22)]
    def check(draw):
        rows, _ = draw('machine', 2, 22, sources, {'rule': spec}, draws=100)
        assert rows
        A = dp.from_spec(spec, 22)
        for row in rows:
            assert dp.dopt(A, row['events'])[0] == row['k'] == 2
    check(STEP.draw_cell)
    def keep_shorter(*args, **kwargs):
        rows, counts = STEP.draw_cell(*args, **kwargs)
        # Exactly two changes from the valid source: req1 is irrelevant, so
        # removing the lone req0 repairs the trace with one change.
        a = ('req0', 'req1') + ('tick',) * 20
        rows.append(dict(events=a, k=2))
        return rows, counts
    with pytest.raises(AssertionError):
        check(keep_shorter)


def test_exact_path_counts_and_valley_mutant():
    A = dp.from_traces([tuple('11')], ('0', '1'))
    a = tuple('00')
    def check(fn):
        result = fn(D.judge_table(A), A, a)
        assert result == dict(useful=1, neutral=0, harmful=0, valley=1, dead_end_rate=.5)
    check(D.exact_path_rates)
    def ignore_valley(fn, A, a):
        actual = D.exact_path_rates(fn, A, a)
        actual['useful'] += actual['valley']
        actual['valley'] = 0
        actual['dead_end_rate'] = 0
        return actual
    with pytest.raises(AssertionError):
        check(ignore_valley)


def test_actual_swapped_pair_registry():
    spec = small_spec(4)
    a = ('req0',) + ('tick',) * 4 + ('req1',) + ('tick',) * 16
    rows = [dict(id='pair-start', machine='toy', rule_id='original', length=22, k=1, events=a)]
    pairs, counts = STEP.pair_registry(rows, {'original': spec})
    assert counts['trigger']['pairs'] >= 1 and counts['trigger']['machines_covered'] == 1
    for pair in pairs:
        choices = {planning_id(s): s for s in STEP.swapped_specs(spec, pair['field'])}
        assert STEP.pair_condition(dp.from_spec(spec, 22),
                                   dp.from_spec(choices[pair['swapped_rule_id']], 22), a)


def test_source_deadline_real_and_stored_deadline_mutant(monkeypatch):
    spec = small_spec(1)
    row = dict(spec_id='base', fsm_hash='machine', horizon=22, k_star=5,
               events=['tick'] * 18 + ['req0'] + ['tick'] * 3)
    records = {'base': SimpleNamespace(spec=spec)}
    def check():
        sources, rules, _ = STEP.kept_sources(records, [row], 'fit')
        assert len(sources) == 1
        prop, _ = E.split_rule(rules[sources[0]['rule_id']])
        assert prop.k == 5
    check()
    monkeypatch.setattr(E, 'spec_at', lambda spec, k: spec)
    with pytest.raises(AssertionError):
        check()


def test_compaction_empty_and_time_varying_automata():
    A = dp.from_traces([tuple('11')], ('0', '1'))
    empty = dp.Automaton(A.alphabet, A.T, A.delta, A.initial, np.zeros(A.n, dtype=bool))
    distances, table = STEP.batch_distances(empty, [[0, 0]], tables=True)
    assert np.isinf(distances).all() and np.isinf(table).all()
    varying = dp.counter(A, tuple('00'), 1)
    labels = list(itertools.product(range(2), repeat=2))
    distances, table = STEP.batch_distances(varying, labels, tables=True)
    assert np.isinf(distances).all() and np.isinf(table).all()


def test_b_optimality_dead_end_distinct_from_validity_mutant():
    A = dp.from_traces([tuple(s) for s in ('001', '110', '111')], ('0', '1'))
    def prefer_110(q):
        return -q[0, 1] - q[1, 1] - q[2, 0]
    def check(solver):
        r = solver(prefer_110, A, tuple('000'), 6)
        assert r.events == tuple('110') and r.success and not r.optimal_success
        assert r.d_history == (1., 2., 2., 2.)
        assert r.first_optimality_dead_end == 0
        assert r.first_validity_dead_end is None
    check(D.round_grad)
    def conflate_dead_ends(*args):
        r = D.round_grad(*args)
        return replace(r, first_optimality_dead_end=r.first_validity_dead_end)
    with pytest.raises(AssertionError):
        check(conflate_dead_ends)


def budget_mismatches(optimal_flag):
    """Corollary 2: the R = T run's optimal flag must equal a fresh run at budget d0."""
    rng, bad, detours = np.random.default_rng(7), 0, 0
    for A, _, a in cases():
        table = rng.standard_normal((A.T, len(A.alphabet)))
        run = D.descend(lambda b, w=table: w - 1.0 * np.array(
            [[float(A.accepts(b[:t] + (e,) + b[t + 1:])) for e in A.alphabet] for t in range(A.T)]), A, a)
        short = D.descend(lambda b, w=table: w - 1.0 * np.array(
            [[float(A.accepts(b[:t] + (e,) + b[t + 1:])) for e in A.alphabet] for t in range(A.T)]), A, a, R=run.d0)
        detours += run.success and len(run.path) - 1 > run.d0
        bad += optimal_flag(run) != short.success
    return bad, detours


def test_corollary2_one_run_gives_optimal_budget():
    bad, detours = budget_mismatches(lambda run: run.optimal_success)
    assert detours > 0  # the check sees runs that succeed only after a detour
    assert bad == 0


def test_corollary2_lenient_threshold_mutant():
    bad, _ = budget_mismatches(lambda run: run.success and len(run.path) - 1 <= run.d0 + 1)
    assert bad > 0


def _pool():
    rng = random.Random(3)
    rows = []
    for machine in ('m1', 'm2'):
        for k in (1, 5):
            for i in range(rng.choice([3, 30])):
                rows.append(dict(id=f'{machine}-{k}-{i}', machine=machine, k=k, length=22))
    return rows, rng


def freeze_defects(freeze_fn, c=20):
    rows, rng = _pool()
    shuffled = rows[:]
    rng.shuffle(shuffled)
    kept, again = freeze_fn(rows, c), freeze_fn(shuffled, c)
    cells, sizes = Counter((r['machine'], r['k']) for r in rows), Counter((r['machine'], r['k']) for r in kept)
    return dict(order=sorted(r['id'] for r in kept) != sorted(r['id'] for r in again),
                size=any(sizes[key] != min(c, n) for key, n in cells.items()))


def test_freeze_d16_real():
    assert freeze_defects(STEP.freeze) == dict(order=False, size=False)


def test_freeze_list_order_mutant():
    def by_list_order(registry, c):
        cells = defaultdict(list)
        for row in registry:
            cells[row['machine'], row['k'], row['length']].append(row)
        return [r for key in sorted(cells) for r in cells[key][:c]]
    assert freeze_defects(by_list_order)['order']


def test_freeze_drops_short_cells_mutant():
    def full_cells_only(registry, c):
        return [r for r in STEP.freeze(registry, c)
                if sum(s['machine'] == r['machine'] and s['k'] == r['k'] for s in registry) >= c]
    assert freeze_defects(full_cells_only)['size']

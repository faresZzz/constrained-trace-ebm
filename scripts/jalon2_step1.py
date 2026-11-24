"""Milestone 2 step 1: guarded counts and H0, without any learned model.

Run with .venv/bin/python scripts/jalon2_step1.py. Only fit/dev are served;
no pairs.json or registry.json is opened. Counts do not select c. The two
seeds below are fixed before the first draw. JSON registries preserve every
accepted distinct draw, rather than silently balancing cells afterwards.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import itertools
import json
import os
from pathlib import Path
import time

import numpy as np

from constrained_trace_ebm import dataset, option_e as E, oracle
from constrained_trace_ebm.exact import dp
from constrained_trace_ebm.fsm import ATOMIC_PROPS, EVENTS, Trace
from constrained_trace_ebm.identity import planning_hash

STEP1_SEED = 20261124
HALVES_SEED = 20261125
DRAWS_PER_CELL = 2000
NEIGHBOUR_SECONDS = 600


def _allowed(split):
    if split not in (dataset.FIT, dataset.DEV, 'sealed'):
        raise PermissionError(f"registry tools serve fit/dev/sealed only, not {split!r}")


class GuardedCorpus:
    """Filter shared JSON containers inside the guard, before constructing specs.

    Shared files contain all splits: decoding their containers is unavoidable.
    No structural-test record is served, compiled, judged, or used in counts.
    Accessors validate the requested split before touching a file.
    """

    def __init__(self, directory):
        self._directory = Path(directory)
        self._cache = {}

    def for_split(self, split):
        if split == 'sealed':
            raise PermissionError('step 1 disk access serves fit/dev only')
        _allowed(split)
        if split not in self._cache:
            p = self._directory
            manifest = json.loads((p / "manifest.json").read_text())
            roots = {r['fsm_hash']: dataset._parse_root(r)
                     for r in json.loads((p / 'roots.json').read_text())
                     if r['split'] == 'train' and dataset.tuning_split(r['fsm_hash'], r['split']) == split}
            vocab = manifest['vocabulary']
            specs = {r['spec_id']: dataset._parse_spec_record(
                r, roots, frozenset(vocab['atomic_props']), frozenset(vocab['events']))
                for r in json.loads((p / 'specs.json').read_text()) if r['fsm_hash'] in roots}
            rows = [r for r in json.loads((p / 'option_e.json').read_text())['traces'] if r['split'] == split]
            assert all(r['spec_id'] in specs and r['fsm_hash'] in roots for r in rows)
            self._cache[split] = (specs, rows)
        return self._cache[split]

    def rows_for_split(self, split):
        return self.for_split(split)[1]

    def specs_for_split(self, split):
        return self.for_split(split)[0]


def half(trace_id):
    """Seeded Bernoulli partition; a trace ID always belongs to exactly one half."""
    digest = hashlib.sha256(f'{HALVES_SEED}|{trace_id}'.encode()).digest()
    return 'X' if digest[0] % 2 == 0 else 'Y'


def trace_id(machine, rule_id, events):
    return hashlib.sha256(json.dumps([machine, rule_id, events], separators=(',', ':')).encode()).hexdigest()


def swapped_specs(spec, field):
    """Every single trigger/response swap, without milestone 1's link filter."""
    prop, others = E.split_rule(spec)
    if field not in ('trigger', 'response'):
        raise ValueError(field)
    for name in EVENTS if field == 'trigger' else ATOMIC_PROPS:
        if name != getattr(prop, field):
            changed = replace(prop, **{field: name})
            yield replace(spec, properties=tuple(sorted((*others, changed), key=lambda p: p.id())))


def _compact(A):
    """Remove structurally unreachable/non-coaccessible states, keep one sink.

    Registry automata are time invariant; reject time-varying inputs here.
    The accepting language, hence all distances, is unchanged.
    """
    if not np.all(A.delta == A.delta[0]):
        return A
    delta = A.delta[0]
    reached, frontier = {A.initial}, {A.initial}
    while frontier:
        frontier = set(delta[list(frontier)].ravel()) - reached
        reached.update(frontier)
    live = set(np.flatnonzero(A.accepting))
    while True:
        more = set(np.flatnonzero(np.isin(delta, list(live)).any(axis=1))) - live
        if not more:
            break
        live.update(more)
    states = sorted(reached & live)
    sink = len(states)
    mapping = np.full(A.n, sink, dtype=np.int64)
    mapping[states] = np.arange(len(states))
    table = np.full((sink + 1, len(A.alphabet)), sink, dtype=np.int64)
    table[:sink] = mapping[delta[states]]
    accepting = np.append(A.accepting[states], False)
    return dp.Automaton(A.alphabet, A.T, dp._static(table, A.T), int(mapping[A.initial]), accepting)


def batch_distances(A, traces, tables=False):
    """Batched float64 (min,+) passes, identical to dp's mismatch recurrence.

    No count semiring is needed for registry filtering. A table is optional;
    chunks bound the memory to O(128 T |Q|). Tests compare to dp and brute force.
    """
    A = _compact(A)
    incoming = []
    for t in range(A.T):
        order = np.argsort(A.delta[t].ravel(), kind="stable")
        targets, starts = np.unique(A.delta[t].ravel()[order], return_index=True)
        incoming.append((order, targets, starts))
    traces = np.asarray(traces, dtype=np.int64)
    ds, tabs = [], []
    n = len(A.alphabet)
    for start in range(0, len(traces), 128):
        labels = traces[start:start + 128]
        b = len(labels)
        B = np.full((A.T + 1, b, A.n), np.inf, dtype=np.float64)
        B[-1, :, A.accepting] = 0
        for t in range(A.T - 1, -1, -1):
            C = np.arange(n)[None, :] != labels[:, t, None]
            B[t] = (B[t + 1][:, A.delta[t]] + C[:, None, :]).min(axis=2)
        ds.append(B[0, :, A.initial])
        if tables:
            F = np.full((b, A.n), np.inf)
            F[:, A.initial] = 0
            table = np.empty((b, A.T, n), dtype=np.float64)
            cost = np.arange(n)[:, None] != np.arange(n)[None, :]
            for t in range(A.T):
                H = (F[:, :, None] + B[t + 1][:, A.delta[t]]).min(axis=1)
                table[:, t] = (H[:, None, :] + cost[None, :, :]).min(axis=2)
                C = np.arange(n)[None, :] != labels[:, t, None]
                nxt = np.full_like(F, np.inf)
                order, targets, starts = incoming[t]
                values = (F[:, :, None] + C[:, None, :]).reshape(b, -1)
                nxt[:, targets] = np.minimum.reduceat(values[:, order], starts, axis=1)
                F = nxt
            tabs.append(table)
    distance = np.concatenate(ds) if ds else np.empty(0)
    return (distance, np.concatenate(tabs)) if tables else distance


def kept_sources(specs, rows, split):
    """D14: source rule deadline is that row's k*, not the stored base deadline."""
    _allowed(split)
    delays = E.SEEN_DELAYS + ((7,) if split in (dataset.DEV, 'sealed') else ())
    sources, rules, automata, source_ids = [], {}, {}, {}
    for row in rows:
        if row['k_star'] not in delays:
            continue
        assert row['horizon'] in (22, 30)
        source_key = row['spec_id'], row['k_star']
        if source_key not in source_ids:
            spec = E.spec_at(specs[row['spec_id']].spec, row['k_star'])
            source_ids[source_key] = planning_hash(spec)
            rules[source_ids[source_key]] = spec
        sid = source_ids[source_key]
        spec = rules[sid]
        key = sid, row['horizon']
        if key not in automata:
            automata[key] = dp.from_spec(spec, row['horizon'])
            rules[sid] = spec
        a = tuple(row['events'])
        assert oracle.check(spec, Trace(events=a)).valid and automata[key].accepts(a)
        sources.append({**row, 'rule_id': sid})
    return sources, rules, automata


def draw_cell(machine, k, length, sources, rules, draws=DRAWS_PER_CELL):
    """Uniform source row, distinct positions, uniform different events; exact k only."""
    rng = E._rng(STEP1_SEED, machine, str(k), str(length))
    candidates = defaultdict(list)
    for _ in range(draws):
        row = sources[rng.randrange(len(sources))]
        labels = [EVENTS.index(e) for e in row['events']]
        for t in rng.sample(range(length), k):
            x = rng.randrange(len(EVENTS) - 1)
            labels[t] = x + (x >= labels[t])
        candidates[row['rule_id']].append(tuple(labels))
    accepted, exact_draws = {}, 0
    for sid, labels in sorted(candidates.items()):
        A = dp.from_spec(rules[sid], length)
        distances = batch_distances(A, labels)
        # Independently audit the grouped pass against the existing count DP.
        for i in sorted({0, len(labels) - 1}):
            a = tuple(EVENTS[x] for x in labels[i])
            assert distances[i] == dp.dopt(A, a)[0]
        for a, d in zip(labels, distances):
            if d != k:
                continue
            exact_draws += 1
            events = tuple(EVENTS[x] for x in a)
            tid = trace_id(machine, sid, events)
            accepted.setdefault(tid, dict(id=tid, machine=machine, rule_id=sid, events=events,
                                         k=k, length=length, half=half(tid)))
    count = len(accepted)
    return list(accepted.values()), dict(machine=machine, k=k, length=length, draws=draws,
        accepted_distinct=count, exact_distance_draws=exact_draws,
        acceptance_rate=count / draws if draws else 0)


def pair_condition(A, B, events):
    """Statement 5: both faulty, swapped distance <=5, disjoint useful neighbours."""
    d = dp.dopt(A, events)[0]
    e = dp.dopt(B, events)[0]
    return (d is not None and e is not None and d > 0 and 0 < e <= 5
            and not np.any((dp.dopt_table(A, events) == d - 1) & (dp.dopt_table(B, events) == e - 1)))


def pair_registry(registry, rules):
    groups = defaultdict(list)
    for row in registry:
        groups[row['rule_id'], row['length']].append(row)
    pairs, counts = [], {f: Counter() for f in ('trigger', 'response')}
    for (sid, length), rows in sorted(groups.items()):
        A = dp.from_spec(rules[sid], length)
        labels = np.array([[EVENTS.index(e) for e in r['events']] for r in rows])
        distances, table = batch_distances(A, labels, tables=True)
        assert np.array_equal(distances, [r['k'] for r in rows])
        useful = table == distances[:, None, None] - 1
        assert np.array_equal(table[0], dp.dopt_table(A, rows[0]['events']))
        for field in counts:
            for spec in swapped_specs(rules[sid], field):
                B = dp.from_spec(spec, length)
                other_id = planning_hash(spec)
                other_d, other_table = batch_distances(B, labels, tables=True)
                eligible = (other_d > 0) & (other_d <= 5)
                disjoint = ~np.any(useful & (other_table == other_d[:, None, None] - 1), axis=(1, 2))
                for i in np.flatnonzero(eligible & disjoint):
                    row = rows[i]
                    counts[field][row['machine']] += 1
                    pairs.append(dict(trace_id=row['id'], machine=row['machine'], field=field,
                                      rule_id=sid, swapped_rule_id=other_id, swapped_distance=int(other_d[i])))
    return pairs, {f: dict(pairs=sum(c.values()), machines_covered=len(c), per_machine=dict(sorted(c.items())))
                   for f, c in counts.items()}


def _machine_job(job):
    machine, sources, rules = job
    started = time.perf_counter()
    registry, cells = [], []
    for length in (22, 30):
        pool = [r for r in sources if r['horizon'] == length]
        if not pool:
            raise ValueError(f'missing source cell {machine}/{length}')
        for k in range(1, 6):
            rows, cell = draw_cell(machine, k, length, pool, rules)
            registry.extend(rows)
            cells.append(cell)
    pairs, counts = pair_registry(registry, rules)
    print(f'counted {machine}: {len(registry)} repairs, {len(pairs)} pairs, '
          f'{time.perf_counter() - started:.1f}s', flush=True)
    return machine, registry, cells, pairs, counts, time.perf_counter() - started


def h0_check(spec, A, traces, counts):
    """Compare existing oracle and product automaton; disagreement is never hidden."""
    for a in traces:
        good = oracle.check(spec, Trace(events=tuple(a))).valid
        other = A.accepts(a)
        counts['checked'] += 1
        if good != other:
            counts['disagreements'] += 1
            if len(counts['examples']) < 5:
                counts['examples'].append(list(a))


def _h0_job(job):
    sid, spec = job
    started = time.perf_counter()
    counts = dict(checked=0, disagreements=0, examples=[])
    h0_check(spec, dp.from_spec(spec, 5), itertools.product(EVENTS, repeat=5), counts)
    for length in (22, 30):
        rng = E._rng(STEP1_SEED, 'H0', sid, str(length))
        h0_check(spec, dp.from_spec(spec, length),
                 (tuple(rng.choice(EVENTS) for _ in range(length)) for _ in range(200)), counts)
    return sid, counts, time.perf_counter() - started


C_PER_CELL = 20  # D16 (author, 24/11 17:06 UTC): at most 20 per (machine, k, length) cell, fewer if it cannot


def freeze_order(trace_id):
    return hashlib.sha256(f'{STEP1_SEED}|freeze|{trace_id}'.encode()).hexdigest()


def freeze(registry, c=C_PER_CELL):
    """D16: per (machine, k, length) cell, the c candidates first in a seeded hash order (all of them if fewer).

    The choice depends only on the trace ids, never on the order of the candidate list.
    """
    cells = defaultdict(list)
    for row in registry:
        cells[row['machine'], row['k'], row['length']].append(row)
    kept = []
    for key in sorted(cells):
        kept.extend(sorted(cells[key], key=lambda r: freeze_order(r['id']))[:c])
    return kept


def fingerprint(rows):
    return hashlib.sha256('\n'.join(sorted(r['id'] for r in rows)).encode()).hexdigest()


def freeze_main(corpus, out, c=C_PER_CELL):
    """Freeze the step-1 candidate pools into the registries, and recount the pairs on them (D15, D16)."""
    guard = GuardedCorpus(corpus)
    report = dict(c=c, seed=STEP1_SEED, halves_seed=HALVES_SEED, splits={})
    for split in (dataset.FIT, dataset.DEV):
        specs, rows = guard.for_split(split)
        _, rules, _ = kept_sources(specs, rows, split)
        pool = json.loads((out / f'repair_{split}.json').read_text())
        registry = freeze(pool, c)
        pairs, counts = pair_registry(registry, rules)
        machines = sorted({r['machine'] for r in pool})
        cells = Counter((r['machine'], r['k'], r['length']) for r in registry)
        empty = [dict(machine=m, k=k, length=L) for m in machines for k in range(1, 6) for L in (22, 30)
                 if cells[m, k, L] == 0]
        report['splits'][split] = dict(
            traces=len(registry), fingerprint=fingerprint(registry), machines=len(machines),
            full_cells=sum(v >= c for v in cells.values()), cells=len(machines) * 10, empty_cells=empty,
            machines_per_k={k: len({m for (m, kk, _) in cells if kk == k}) for k in range(1, 6)},
            halves={h: sum(r['half'] == h for r in registry) for h in ('X', 'Y')},
            pairs={f: dict(pairs=v['pairs'], machines_covered=v['machines_covered']) for f, v in counts.items()})
        write_json(out / f'registry_{split}.json', registry)
        write_json(out / f'pairs_registry_{split}.json', pairs)
        print(split, json.dumps({k: v for k, v in report['splits'][split].items() if k != 'empty_cells'}), flush=True)
    report['g2_required'] = {f: report['splits']['dev']['pairs'][f]['machines_covered'] >= 10
                             for f in ('trigger', 'response')}
    write_json(out / 'freeze.json', report)
    return report


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=Path('data/corpus_j1'))
    parser.add_argument('--out', type=Path, default=Path('results/jalon2/step1'))
    parser.add_argument('--workers', type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument('--freeze', action='store_true', help='freeze the registries from the written pools (D16)')
    args = parser.parse_args(argv)
    if args.freeze:
        return freeze_main(args.corpus, args.out)
    start = time.perf_counter()
    print(f'step 1 pid={os.getpid()}, workers={args.workers}', flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    guard = GuardedCorpus(args.corpus)
    report = dict(seed=STEP1_SEED, halves_seed=HALVES_SEED, draws_per_cell=DRAWS_PER_CELL,
                  workers=args.workers, c=None, splits={}, h0={})
    all_registry, all_rules, h0_specs = {}, {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in (dataset.FIT, dataset.DEV):
            stage = time.perf_counter()
            specs, rows = guard.for_split(split)
            sources, rules, _ = kept_sources(specs, rows, split)
            print(f'{split}: {len(sources)} valid source rows checked', flush=True)
            groups = defaultdict(list)
            for row in sources:
                groups[row['fsm_hash']].append(row)
            registry, cells, pairs = [], [], []
            per_machine, halves = {}, {}
            jobs = [(m, rs, {sid: rules[sid] for sid in {r['rule_id'] for r in rs}})
                    for m, rs in sorted(groups.items())]
            for i, (machine, rs, cs, ps, pc, secs) in enumerate(pool.map(_machine_job, jobs), 1):
                registry.extend(rs)
                cells.extend(cs)
                pairs.extend(ps)
                per_machine[machine] = pc
                halves[machine] = {h: sum(r['half'] == h for r in rs) for h in ('X', 'Y')}
                print(f'{split} machine {i}/{len(jobs)}: {len(rs)} repairs, {len(ps)} pairs, {secs:.1f}s', flush=True)
            pair_counts = {}
            for field in ('trigger', 'response'):
                by_machine = {m: per_machine[m][field]['pairs'] for m in sorted(groups)}
                pair_counts[field] = dict(pairs=sum(by_machine.values()),
                    machines_covered=sum(v > 0 for v in by_machine.values()), per_machine=by_machine)
            report['splits'][split] = dict(source_rows=len(sources), machines=len(groups),
                accepted_distinct=len(registry), min_per_cell=min(c['accepted_distinct'] for c in cells),
                cells=cells, halves=halves, pairs=pair_counts, seconds=time.perf_counter() - stage)
            write_json(args.out / f'repair_{split}.json', registry)
            write_json(args.out / f'pairs_{split}.json', pairs)
            all_registry[split], all_rules[split] = registry, rules
            # Every corpus spec, even when it has no kept source row. Equivalent
            # deadline variants are deduplicated by their full planning identity.
            expanded = {}
            for record in specs.values():
                for k in E.GRID_EXTRA:
                    spec = E.spec_at(record.spec, k)
                    expanded[planning_hash(spec)] = spec
            h0_specs[split] = expanded
            write_json(args.out / 'summary.json', report)
            print(f'{split}: {len(registry)} repairs; min/cell {report["splits"][split]["min_per_cell"]}; '
                  f'pairs {pair_counts["trigger"]["pairs"]}/{pair_counts["response"]["pairs"]}; '
                  f'{report["splits"][split]["seconds"]:.1f}s', flush=True)
        for split in (dataset.FIT, dataset.DEV):
            stage = time.perf_counter()
            total = dict(checked=0, disagreements=0, examples=[], rules=len(h0_specs[split]),
                         exhaustive_checked=0, random_checked=0)
            jobs = sorted(h0_specs[split].items())
            for i, (sid, counts, seconds) in enumerate(pool.map(_h0_job, jobs), 1):
                total['checked'] += counts['checked']
                total['exhaustive_checked'] += len(EVENTS) ** 5
                total['random_checked'] += 400
                total['disagreements'] += counts['disagreements']
                total['examples'].extend(dict(rule_id=sid, events=e) for e in counts['examples'])
                if i % 100 == 0:
                    print(f'H0 {split} {i}/{len(jobs)} rules, {time.perf_counter() - stage:.1f}s', flush=True)
            total['base_seconds'] = time.perf_counter() - stage
            report['h0'][split] = total
            write_json(args.out / 'summary.json', report)
    # Timed sweep, separate from exhaustive/random H0, over the actual rules of
    # drawn repair cells. Every a0 is checked even when the neighbour cap binds.
    for split in (dataset.FIT, dataset.DEV):
        stage = time.perf_counter()
        rows, rules = all_registry[split], all_rules[split]
        groups = defaultdict(list)
        for row in rows:
            groups[row['rule_id'], row['length']].append(row)
        counts = dict(checked=0, disagreements=0, examples=[])
        registry_start = time.perf_counter()
        for (sid, length), group in sorted(groups.items()):
            for k in E.GRID_EXTRA:
                spec = E.spec_at(rules[sid], k)
                h0_check(spec, dp.from_spec(spec, length), (r['events'] for r in group), counts)
        print(f'H0 {split}: {counts["checked"]} registry/deadline checks in '
              f'{time.perf_counter() - registry_start:.1f}s', flush=True)
        report['h0'][split]['registry_checked'] = counts['checked']
        before = counts['checked']
        cap_start, capped = time.perf_counter(), False
        swept = 0
        for (sid, length), group in sorted(groups.items()):
            monitors = [(E.spec_at(rules[sid], k), dp.from_spec(E.spec_at(rules[sid], k), length))
                        for k in E.GRID_EXTRA]
            for row in group:
                if time.perf_counter() - cap_start >= NEIGHBOUR_SECONDS / 2:
                    capped = True
                    break
                a = tuple(row['events'])
                neighbours = [a[:t] + (e,) + a[t + 1:] for t in range(length) for e in EVENTS if e != a[t]]
                for spec, A in monitors:
                    h0_check(spec, A, neighbours, counts)
                swept += 1
            if capped:
                break
        total = report['h0'][split]
        total.update(registry_and_neighbour_seconds=time.perf_counter() - stage,
                     neighbour_checked=counts['checked'] - before, neighbour_traces_swept=swept,
                     neighbour_traces_total=len(rows), neighbour_sweep_capped=capped,
                     neighbour_cap_seconds=NEIGHBOUR_SECONDS / 2)
        total['checked'] += counts['checked']
        total['disagreements'] += counts['disagreements']
        total['examples'].extend(counts['examples'])
        print(f'H0 {split}: {total["disagreements"]} disagreements / {total["checked"]} checks; '
              f'neighbours capped={capped}; {time.perf_counter() - stage:.1f}s', flush=True)
    report['seconds'] = time.perf_counter() - start
    report['g2_coverage'] = {f: report['splits']['dev']['pairs'][f]['machines_covered'] >= 10
                             for f in ('trigger', 'response')}
    write_json(args.out / 'summary.json', report)
    print(json.dumps(dict(seconds=report['seconds'], g2_coverage=report['g2_coverage']), indent=2), flush=True)
    assert all(h['disagreements'] == 0 for h in report['h0'].values()), 'H0 failed; see summary.json'


if __name__ == '__main__':
    main()

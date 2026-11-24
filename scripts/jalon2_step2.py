"""Milestone 2 step 2. Invoke with .venv/bin/python; no model is read.

Only aggregate counts and hashes leave the ignored sealed-data directory.
The CLI explicitly launches the long jobs; importing it launches nothing.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

from constrained_trace_ebm import build, dataset, jalon1, option_e
from constrained_trace_ebm.exact import sealed

_module_spec = importlib.util.spec_from_file_location('jalon2_step1', Path(__file__).with_name('jalon2_step1.py'))
STEP = importlib.util.module_from_spec(_module_spec)
_module_spec.loader.exec_module(STEP)
DRAW_DIR = Path('data/corpus_j2_draw')
SEALED_DIR = Path('data/corpus_j2_sealed')
REPORT_DIR = Path('results/jalon2/step2')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def compare_repro(directory, expected):
    """Compare regenerated files only, using the original manifest's hashes."""
    files = {}
    for name, wanted in sorted(expected.items()):
        path = Path(directory) / name
        actual = sha256(path) if path.is_file() else None
        files[name] = dict(expected=wanted, actual=actual, equal=actual == wanted)
    return dict(equal=all(r['equal'] for r in files.values()), files=files)


def _build(seed, out):
    # The builder owns generation; its diagnostics must not expose sealed roots.
    with open(os.devnull, 'w') as quiet, redirect_stdout(quiet):
        return build.build(seed, out, n_candidate_roots=sealed.N_CANDIDATE_ROOTS)


def repro(out):
    started = time.perf_counter()
    _build(sealed.J1_SEED, out)
    manifest = json.loads((sealed.J1_DIR / 'manifest.json').read_text())
    report = compare_repro(out, manifest['materialized_file_hashes'])
    report['seconds'] = time.perf_counter() - started
    STEP.write_json(out / 'repro.json', report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report['equal'] else 1


def draw(out):
    started = time.perf_counter()
    corpus = _build(sealed.SEALED_SEED, out)
    print(json.dumps(dict(seconds=time.perf_counter() - started,
                          roots_by_split=dict(Counter(corpus.splits.values()))), sort_keys=True))
    return 0


def heldout_corpus(directory):
    """Discard train rows at their split field, before constructing any records.

    Do not load pairs/registry, or use load_corpus: neither is needed by option E.
    This accessor is for the NEW draw only, never for corpus_j1.
    """
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    roots = {r['fsm_hash']: dataset._parse_root(r)
             for r in json.loads((directory / 'roots.json').read_text())
             if r['split'] == dataset.TEST_STRUCTURAL}
    vocab = manifest['vocabulary']
    specs = {r['spec_id']: dataset._parse_spec_record(
        r, roots, frozenset(vocab['atomic_props']), frozenset(vocab['events']))
        for r in json.loads((directory / 'specs.json').read_text()) if r['fsm_hash'] in roots}
    return dataset.FrozenCorpus(manifest, roots, specs, (), ())


def filter_against_j1(roots):
    """D18's sole exception: read old FSMs only for descriptor comparisons.

    No old specs, pairs, registries or option-E records are opened or counted.
    Nothing describing an old root is printed or written.
    """
    scalers = sealed.j1_scalers()
    old = [dataset._parse_root(r) for r in json.loads((sealed.J1_DIR / 'roots.json').read_text())]
    return sealed.near_filter(roots, old, scalers, sealed.D_NEAR_J1)


def option_rows(corpus, kept_hashes):
    # Filtering AFTER sampling equals filtering BEFORE: every cell has its own
    # _rng(seed, cell, name, str(h), str(k)); it never consumes another cell's RNG.
    # cells() also chooses its base spec within one machine. See test_sealed.py.
    result = option_e.build(corpus, jalon1.SEED, n_fit=12, n_eval=4)
    return [r for r in result['traces']
            if r['split'] == dataset.TEST_STRUCTURAL and r['fsm_hash'] in kept_hashes]


def repair_pool(machines, sources, rules):
    """Step 1's per-machine draw (`_machine_job`), in the same order, for any split.

    One deviation from step 1: a machine without a source row at one length is not an
    error; its five cells at that length stay empty (D16) and the (machine, length) is
    counted in `missing`. The frozen dev registry is reproduced by this function
    (journal, step 2: same fingerprint as step 1).
    """
    grouped = defaultdict(list)
    for row in sources:
        grouped[row['fsm_hash']].append(row)
    pool, missing = [], 0
    for machine in sorted(machines):
        for length in (22, 30):
            source = [r for r in grouped[machine] if r['horizon'] == length]
            if not source:
                missing += 1
                continue
            for k in range(1, 6):
                candidates, _ = STEP.draw_cell(machine, k, length, source, rules, draws=STEP.DRAWS_PER_CELL)
                pool.extend(candidates)
    return pool, missing


def seal():
    started = time.perf_counter()
    times = {}
    corpus = heldout_corpus(DRAW_DIR)
    stage = time.perf_counter()
    kept, dropped = filter_against_j1(corpus.roots)
    times['near_filter'] = time.perf_counter() - stage
    stage = time.perf_counter()
    rows = option_rows(corpus, {r.fsm_hash for r in kept})
    sources, rules, _ = STEP.kept_sources(corpus.specs, rows, 'sealed')
    times['option_e'] = time.perf_counter() - stage
    stage = time.perf_counter()
    pool, missing = repair_pool([r.fsm_hash for r in kept], sources, rules)
    registry = STEP.freeze(pool, c=20)
    times['repair_registry'] = time.perf_counter() - stage
    stage = time.perf_counter()
    pairs, counts = STEP.pair_registry(registry, rules)
    times['pairs'] = time.perf_counter() - stage
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    STEP.write_json(SEALED_DIR / sealed.REGISTRY_FILE, registry)
    STEP.write_json(SEALED_DIR / sealed.PAIRS_FILE, pairs)
    hashes = {name: sha256(SEALED_DIR / name) for name in (sealed.REGISTRY_FILE, sealed.PAIRS_FILE)}
    cells = Counter((r['machine'], r['k'], r['length']) for r in registry)
    report = dict(seed=sealed.SEALED_SEED, option_e_seed=jalon1.SEED,
                  step1_seed=STEP.STEP1_SEED, halves_seed=STEP.HALVES_SEED,
                  c=20, draws_per_cell=STEP.DRAWS_PER_CELL,
                  machines_drawn=len(corpus.roots), machines_kept=len(kept),
                  machines_dropped=dict(identical=sum(v == 'identical' for v in dropped.values()),
                                        near=sum(v == 'near' for v in dropped.values())),
                  traces=len(registry), fingerprint=STEP.fingerprint(registry),
                  source_less_lengths=missing, full_cells=sum(v == 20 for v in cells.values()),
                  empty_cells=len(kept) * 10 - len(cells),
                  machines_per_k={k: len({m for m, kk, _ in cells if kk == k}) for k in range(1, 6)},
                  halves={h: sum(r['half'] == h for r in registry) for h in ('X', 'Y')},
                  pairs={f: dict(pairs=v['pairs'], machines_covered=v['machines_covered'])
                         for f, v in counts.items()}, materialized_file_hashes=hashes,
                  seconds=time.perf_counter() - started, durations=times)
    STEP.write_json(REPORT_DIR / 'freeze.json', report)
    STEP.write_json(REPORT_DIR / 'summary.json', report)
    print(json.dumps(report, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('repro')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('draw')
    p.add_argument('--out', type=Path, default=DRAW_DIR)
    sub.add_parser('seal')
    args = parser.parse_args(argv)
    return seal() if args.command == 'seal' else globals()[args.command](args.out)


if __name__ == '__main__':
    raise SystemExit(main())

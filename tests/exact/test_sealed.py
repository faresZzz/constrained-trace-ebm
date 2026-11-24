"""Sealed-set contracts, exercised on real code and retained realistic mutants.

All data is synthetic and lives in pytest temporary directories. No production
corpus or sealed registry is accessed, even by the negative controls.
"""

from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from constrained_trace_ebm import build, dataset, descriptors, generator, option_e as E
from constrained_trace_ebm.exact import sealed as S
from constrained_trace_ebm.fsm import handshake
from constrained_trace_ebm.identity import fsm_hash, planning_hash, safety_hash

_spec = importlib.util.spec_from_file_location('jalon2_step2', Path(__file__).resolve().parents[2] / 'scripts/jalon2_step2.py')
STEP2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(STEP2)


@pytest.fixture(autouse=True)
def forbid_production_data(monkeypatch):
    original = Path.open

    def guarded(path, *args, **kwargs):
        resolved = path.resolve()
        project_data = Path(__file__).resolve().parents[2] / 'data'
        if resolved.is_relative_to(project_data) and any(
                p == 'corpus_j1' or p.startswith('corpus_j2_') for p in resolved.parts):
            raise AssertionError('tests must not open production milestone data')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded)


def check_lock(read, lock):
    with pytest.raises(PermissionError):
        read(lock, 'A0', 0)
    assert not lock.exists()
    S.declare(lock, 'A1')
    before = lock.read_bytes()
    S.declare(lock, 'A1')
    assert lock.read_bytes() == before
    with pytest.raises(PermissionError):
        S.declare(lock, 'A2')
    assert lock.read_bytes() == before
    read(lock, 'A0', 0)  # D13 permits a control or another arm first.
    before = lock.read_bytes()
    with pytest.raises(PermissionError):
        read(lock, 'A0', 0)
    assert lock.read_bytes() == before
    read(lock, 'A0', 1)
    read(lock, 'handwritten', 0)
    state = json.loads(lock.read_text())
    assert state['retained_arm'] == 'A1'
    assert [(r['arm'], r['seed']) for r in state['reads']] == [('A0', 0), ('A0', 1), ('handwritten', 0)]
    from datetime import datetime
    assert all(datetime.fromisoformat(r['utc']).utcoffset().total_seconds() == 0 for r in state['reads'])


def test_lock_real_and_duplicate_mutant(tmp_path):
    check_lock(S.read_once, tmp_path / 'real.json')

    def admits_duplicate(lock, arm, seed):
        if lock.exists():
            state = json.loads(lock.read_text())
            state['reads'] = [r for r in state['reads'] if (r['arm'], r['seed']) != (arm, seed)]
            lock.write_text(json.dumps(state))
        S.read_once(lock, arm, seed)

    with pytest.raises(pytest.fail.Exception):
        check_lock(admits_duplicate, tmp_path / 'mutant.json')


def check_integrity(loader, directory, lock, manifest):
    rows = [{'id': 'synthetic'}]
    registry = directory / S.REGISTRY_FILE
    payload = json.dumps(rows).encode()
    registry.write_bytes(payload)
    pairs = directory / S.PAIRS_FILE
    pair_payload = json.dumps([{'trace_id': 'synthetic'}]).encode()
    pairs.write_bytes(pair_payload)
    manifest.write_text(json.dumps({'materialized_file_hashes': {
        S.REGISTRY_FILE: hashlib.sha256(payload).hexdigest(), S.PAIRS_FILE: hashlib.sha256(pair_payload).hexdigest()}}))
    S.declare(lock, 'A1')
    out = loader(directory, lock, 'A0', 0)
    assert (out[S.REGISTRY_FILE] if isinstance(out, dict) else out) == rows
    before = lock.read_bytes()
    # One byte changed in the pair registry alone must already refuse the read.
    pairs.write_bytes(pair_payload.replace(b'synthetic', b'Synthetic', 1))
    with pytest.raises(PermissionError):
        loader(directory, lock, 'A0', 1)
    assert lock.read_bytes() == before
    pairs.write_bytes(pair_payload)
    registry.write_bytes(payload.replace(b'synthetic', b'Synthetic', 1))
    with pytest.raises(PermissionError):
        loader(directory, lock, 'A0', 1)
    assert lock.read_bytes() == before
    # A hash rejection cannot even create an undeclared lock or its sidecar.
    other = directory / 'absent.json'
    with pytest.raises(PermissionError):
        loader(directory, other, 'A0', 2)
    assert not other.exists() and not other.with_name(other.name + '.guard').exists()


def test_load_integrity_real_and_mutants(tmp_path, monkeypatch):
    manifest = tmp_path / 'freeze.json'
    monkeypatch.setattr(S, 'FREEZE_PATH', manifest)
    check_integrity(S.load_sealed, tmp_path, tmp_path / 'real.json', manifest)

    def skips_hash(directory, lock, arm, seed):
        S.read_once(lock, arm, seed)
        return json.loads((directory / S.REGISTRY_FILE).read_text())

    with pytest.raises(pytest.fail.Exception):
        check_integrity(skips_hash, tmp_path, tmp_path / 'skip.json', manifest)

    def consumes_before_hash(directory, lock, arm, seed):
        S.read_once(lock, arm, seed)
        for name, expected in json.loads(manifest.read_text())['materialized_file_hashes'].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise PermissionError('hash mismatch after consuming the read')
        return json.loads((directory / S.REGISTRY_FILE).read_text())

    with pytest.raises(AssertionError):
        check_integrity(consumes_before_hash, tmp_path, tmp_path / 'early.json', manifest)

    def registry_only(directory, lock, arm, seed):
        payload = (directory / S.REGISTRY_FILE).read_bytes()
        expected = json.loads(manifest.read_text())['materialized_file_hashes'][S.REGISTRY_FILE]
        if hashlib.sha256(payload).hexdigest() != expected:
            raise PermissionError('registry hash mismatch')
        S.read_once(lock, arm, seed)
        return json.loads(payload)

    with pytest.raises(pytest.fail.Exception):
        check_integrity(registry_only, tmp_path, tmp_path / 'regonly.json', manifest)


def roots_for_filter():
    # Known scalar descriptors isolate precisely the D18 quantifier and boundary.
    return [SimpleNamespace(fsm_hash=h, fsm=x, tuning_split=split)
            for h, x, split in [('a', 0., 'fit'), ('b', 10., 'test_structural'),
                                ('c', 10.25, 'test_structural'), ('d', 30., 'test_structural')]]


def check_near(fn):
    a, b, c, d = roots_for_filter()
    kept, dropped = fn([d, c, a], [a, b], {}, .25)
    assert [r.fsm_hash for r in kept] == ['d']
    assert dropped == {'a': 'identical', 'c': 'near'}
    for new, old in [([a, c, d], [b, a]), ([c, d, a], [a, b])]:
        k, drop = fn(new, old, {}, .25)
        assert [r.fsm_hash for r in k] == ['d'] and list(drop.items()) == list(dropped.items())
    # Strictly outside is kept, even when arbitrarily close to the boundary.
    assert [r.fsm_hash for r in fn([c], [b], {}, .249999)[0]] == ['c']


def test_d18_real_and_boundary_fit_only_identity_order_mutants(monkeypatch):
    monkeypatch.setattr(descriptors, 'descriptor', lambda fsm, scalers: fsm)
    monkeypatch.setattr(descriptors, 'descriptor_distance', lambda a, b: abs(a - b))
    check_near(S.near_filter)

    def mutant(new, old, scalers, threshold, *, strict=False, fit_only=False, ignore_identity=False, unsorted=False):
        if fit_only:
            old = [r for r in old if r.tuning_split == 'fit']
        kept, dropped = [], {}
        for root in new if unsorted else sorted(new, key=lambda r: r.fsm_hash):
            if not ignore_identity and root.fsm_hash in {r.fsm_hash for r in old}:
                dropped[root.fsm_hash] = 'identical'
            elif any(abs(root.fsm - r.fsm) < threshold if strict else abs(root.fsm - r.fsm) <= threshold for r in old):
                dropped[root.fsm_hash] = 'near'
            else:
                kept.append(root)
        return kept, dropped

    for setting in ('strict', 'fit_only', 'ignore_identity', 'unsorted'):
        # Unsorted needs two rejected roots to expose dict order.
        with pytest.raises(AssertionError):
            check_near(lambda *args: mutant(*args, **{setting: True}))


def test_d18_real_descriptors_and_wrong_scale_mutant():
    a = handshake().fsm
    b = replace(a, transitions={**a.transitions, (0, 'rel1'): 0})
    scalers = descriptors.fit_scalers([a, b])
    old = dataset.RootRecord(fsm_hash(a), a, 'test_structural', 'test_structural')
    new = dataset.RootRecord(fsm_hash(b), b, 'test_structural', 'test_structural')
    distance = descriptors.descriptor_distance(descriptors.descriptor(a, scalers), descriptors.descriptor(b, scalers))
    assert distance > 0

    def check(fn):
        assert fn([new], [old], scalers, distance)[1] == {new.fsm_hash: 'near'}
        assert fn([new], [old], scalers, distance / 2)[0] == [new]

    check(S.near_filter)
    with pytest.raises(AssertionError):
        check(lambda new, old, scalers, d: S.near_filter(new, old, scalers, d / 2))


def small_corpus():
    roots, specs = {}, {}
    raw = handshake()
    base = replace(raw, properties=tuple(sorted(raw.properties, key=lambda p: p.id())))
    variants = [base, replace(base, fsm=replace(base.fsm, transitions={**base.fsm.transitions, (0, 'rel1'): 0}))]
    for spec in variants:
        h, sid = fsm_hash(spec.fsm), planning_hash(spec)
        roots[h] = dataset.RootRecord(h, spec.fsm, 'test_structural', 'test_structural')
        specs[sid] = dataset.SpecRecord(sid, h, safety_hash(spec), spec)
    return dataset.FrozenCorpus({}, roots, specs, (), ())


def check_option_filter(builder):
    corpus = small_corpus()
    # Keep the second cell: a shared RNG would consume the discarded cell first.
    ordered = sorted(E.cells(corpus).items())
    keep = {ordered[-1][1][0]}
    after = [r for r in builder(corpus)['traces'] if r['fsm_hash'] in keep]
    reduced = replace(corpus, roots={h: r for h, r in corpus.roots.items() if h in keep},
                      specs={s: r for s, r in corpus.specs.items() if r.fsm_hash in keep})
    before = builder(reduced)['traces']
    assert after and after == before
    return corpus, keep, after


def test_option_e_filter_after_equals_before_and_shared_rng_mutant(monkeypatch):
    def real(corpus):
        return E.build(corpus, 20261116, n_fit=12, n_eval=4)

    corpus, keep, expected = check_option_filter(real)
    assert STEP2.option_rows(corpus, keep) == expected
    original = E._rng

    def shared_rng_builder(corpus):
        rng = original(20261116, 'shared')
        with monkeypatch.context() as m:
            m.setattr(E, '_rng', lambda *args: rng)
            return real(corpus)

    with pytest.raises(AssertionError):
        check_option_filter(shared_rng_builder)


def check_repro(compare, directory):
    path = directory / 'sample.json'
    path.write_bytes(b'[0]')
    wanted = {'sample.json': hashlib.sha256(b'[0]').hexdigest()}
    assert compare(directory, wanted)['equal']
    path.write_bytes(b'[1]')
    report = compare(directory, wanted)
    assert not report['equal'] and not report['files']['sample.json']['equal']
    path.unlink()
    assert not compare(directory, wanted)['equal']


def test_repro_identical_changed_missing_and_always_equal_mutant(tmp_path):
    check_repro(STEP2.compare_repro, tmp_path)
    with pytest.raises(AssertionError):
        check_repro(lambda directory, wanted: {'equal': True}, tmp_path)


def test_j1_scalers_seed_size_hash_and_mutants(tmp_path, monkeypatch):
    # A tiny pilot substitutes only the expensive draw; seed and size are asserted.
    pool = [handshake().fsm]
    (tmp_path / 'manifest.json').write_text(json.dumps({'pilot_pool_hash': generator.pilot_pool_hash(pool)}))
    monkeypatch.setattr(S, 'J1_DIR', tmp_path)
    calls = []

    def pilot(seed, size):
        calls.append((seed, size))
        return pool

    monkeypatch.setattr(generator, 'build_pilot_pool', pilot)

    def check(fn):
        assert fn() == descriptors.fit_scalers(pool)
        assert calls[-1] == (build._derive_seed(20260808, 'pilot'), 4000)
        (tmp_path / 'manifest.json').write_text(json.dumps({'pilot_pool_hash': 'wrong'}))
        with pytest.raises(ValueError):
            fn()

    check(S.j1_scalers)
    with pytest.raises(pytest.fail.Exception):
        check(lambda: descriptors.fit_scalers(pilot(build._derive_seed(20260808, 'pilot'), 4000)))


def test_lock_missing_declaration_changed_arm_and_identity_mutants(tmp_path, monkeypatch):
    def declaration_contract(declare):
        lock = tmp_path / 'declared.json'
        lock.unlink(missing_ok=True)
        declare(lock, 'A1')
        before = lock.read_bytes()
        declare(lock, 'A1')
        assert lock.read_bytes() == before
        with pytest.raises(PermissionError):
            declare(lock, 'A2')
        assert lock.read_bytes() == before

    declaration_contract(S.declare)

    def overwrite(lock, arm):
        lock.write_text(json.dumps({'retained_arm': arm, 'reads': []}))

    with pytest.raises(pytest.fail.Exception):
        declaration_contract(overwrite)

    def missing_declaration_contract(read):
        lock = tmp_path / 'undeclared.json'
        lock.unlink(missing_ok=True)
        with pytest.raises(PermissionError):
            read(lock, 'A0', 0)
        assert not lock.exists()

    missing_declaration_contract(S.read_once)

    def auto_declare(lock, arm, seed):
        if not lock.exists():
            S.declare(lock, arm)
        S.read_once(lock, arm, seed)

    with pytest.raises(pytest.fail.Exception):
        missing_declaration_contract(auto_declare)


def test_source_rules_sealed_equals_dev_and_fit_convention_mutant():
    corpus = small_corpus()
    rows = E.build(corpus, 20261116, n_fit=12, n_eval=4)['traces']
    rows = [r for r in rows if r['k_star'] in E.SEEN_DELAYS + (7,)]
    assert any(r['k_star'] == 7 for r in rows)

    def check(split):
        sources, rules, _ = STEP2.STEP.kept_sources(corpus.specs, rows, split)
        assert len(sources) == len(rows)
        assert {E.split_rule(s)[0].k for s in rules.values()} == {5, 6, 7, 8, 9}

    check('sealed')
    with pytest.raises(AssertionError):
        check('fit')
    with pytest.raises(PermissionError):
        STEP2.STEP.GuardedCorpus(Path('not-opened')).for_split('sealed')


def test_heldout_reader_discards_train_before_parsing_and_mutant(tmp_path, monkeypatch):
    corpus = small_corpus()
    manifest = {}
    from constrained_trace_ebm.fsm import ATOMIC_PROPS, EVENTS
    manifest['vocabulary'] = dict(atomic_props=ATOMIC_PROPS, events=EVENTS)
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    rows = [dict(fsm_hash=h, split='test_structural', **build._serialize_fsm(r.fsm))
            for h, r in corpus.roots.items()]
    # Poisoned train payload: only the split field may be inspected.
    (tmp_path / 'roots.json').write_text(json.dumps([{'split': 'train'}, *rows]))
    (tmp_path / 'specs.json').write_text(json.dumps([build._serialize_spec(r.spec) for r in corpus.specs.values()]))
    loaded = STEP2.heldout_corpus(tmp_path)
    assert loaded.roots == corpus.roots and loaded.specs == corpus.specs
    assert not loaded.pairs and not loaded.registry

    def parses_train():
        return [dataset._parse_root(r) for r in json.loads((tmp_path / 'roots.json').read_text())]

    with pytest.raises(KeyError):
        parses_train()


def test_atomic_lock_replacement_and_interrupted_write(tmp_path, monkeypatch):
    lock = tmp_path / 'lock.json'
    S.declare(lock, 'A1')
    before = lock.read_bytes()
    calls = []

    def interrupted(source, target):
        calls.append((source, target))
        # The old file must still be intact up to the atomic rename.
        assert lock.read_bytes() == before
        assert json.loads(Path(source).read_text())['reads'][0]['arm'] == 'A0'
        raise OSError('simulated interruption')

    with monkeypatch.context() as m:
        m.setattr(S.os, 'replace', interrupted)
        with pytest.raises(OSError, match='simulated interruption'):
            S.read_once(lock, 'A0', 0)
    assert calls and lock.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ['lock.json', 'lock.json.guard']
    S.read_once(lock, 'A0', 0)
    assert len(json.loads(lock.read_text())['reads']) == 1

    def direct_write(path, state):
        path.write_text(json.dumps(state))

    with monkeypatch.context() as m:
        m.setattr(S, '_atomic_write', direct_write)
        m.setattr(S.os, 'replace', interrupted)
        with pytest.raises(pytest.fail.Exception):
            with pytest.raises(OSError):
                S.read_once(lock, 'A0', 1)


def test_cli_repro_and_draw_seed_defaults_and_failure_exit(tmp_path, monkeypatch, capsys):
    calls = []
    old = tmp_path / 'old'
    old.mkdir()
    (old / 'manifest.json').write_text(json.dumps({'materialized_file_hashes': {
        'roots.json': hashlib.sha256(b'[]').hexdigest()}}))
    monkeypatch.setattr(S, 'J1_DIR', old)

    def fake_build(seed, out, **kwargs):
        calls.append((seed, out, kwargs))
        out.mkdir()
        (out / 'roots.json').write_bytes(b'[]')
        print('machine description that must be suppressed')
        return SimpleNamespace(splits={'secret-root-a': 'train', 'secret-root-b': 'test_structural'})

    monkeypatch.setattr(build, 'build', fake_build)
    out = tmp_path / 'repro'
    assert STEP2.main(['repro', '--out', str(out)]) == 0
    assert calls[-1] == (20260808, out, {'n_candidate_roots': 4000})
    assert json.loads((out / 'repro.json').read_text())['equal']
    assert 'machine description' not in capsys.readouterr().out
    (old / 'manifest.json').write_text(json.dumps({'materialized_file_hashes': {'roots.json': 'wrong'}}))
    assert STEP2.main(['repro', '--out', str(tmp_path / 'bad')]) == 1
    assert not json.loads((tmp_path / 'bad/repro.json').read_text())['equal']
    capsys.readouterr()
    draw = tmp_path / 'draw'
    assert STEP2.main(['draw', '--out', str(draw)]) == 0
    assert calls[-1] == (20261126, draw, {'n_candidate_roots': 4000})
    output = json.loads(capsys.readouterr().out)
    assert output['roots_by_split'] == {'train': 1, 'test_structural': 1}
    assert set(output) == {'seconds', 'roots_by_split'}
    # Mutant: a reproduction mismatch is reported as a successful CLI exit.
    with monkeypatch.context() as m:
        m.setattr(STEP2, 'repro', lambda out: 0)
        with pytest.raises(AssertionError):
            assert STEP2.main(['repro', '--out', str(tmp_path / 'ignored')]) == 1


def test_seal_counts_freeze_and_no_machine_disclosure(tmp_path, monkeypatch, capsys):
    corpus = small_corpus()
    kept = [next(iter(corpus.roots.values()))]
    other = next(h for h in corpus.roots if h != kept[0].fsm_hash)
    monkeypatch.setattr(STEP2, 'heldout_corpus', lambda directory: corpus)
    monkeypatch.setattr(STEP2, 'filter_against_j1', lambda roots: (kept, {other: 'near'}))
    monkeypatch.setattr(STEP2, 'SEALED_DIR', tmp_path / 'sealed')
    monkeypatch.setattr(STEP2, 'REPORT_DIR', tmp_path / 'reports')
    monkeypatch.setattr(S, 'FREEZE_PATH', tmp_path / 'reports/freeze.json')

    def fake_draw(machine, k, length, sources, rules, draws):
        assert machine == kept[0].fsm_hash and draws == 2000
        assert all(r['fsm_hash'] == machine and r['horizon'] == length for r in sources)
        if k == 5:
            return [], {}  # Two empty cells must be counted, including this k.
        n = 21 if k == 1 else 3
        return [dict(id=f'{k}/{length}/{i}', machine=machine, k=k, length=length,
                     half=STEP2.STEP.half(f'{k}/{length}/{i}')) for i in range(n)], {}

    monkeypatch.setattr(STEP2.STEP, 'draw_cell', fake_draw)
    monkeypatch.setattr(STEP2.STEP, 'pair_registry', lambda registry, rules: (
        [{'trace_id': registry[0]['id']}], {'trigger': {'pairs': 1, 'machines_covered': 1},
                                         'response': {'pairs': 0, 'machines_covered': 0}}))
    assert STEP2.main(['seal']) == 0
    output = capsys.readouterr().out
    assert all(h not in output for h in corpus.roots)
    report = json.loads(output)
    assert report['machines_drawn'] == 2 and report['machines_kept'] == 1
    assert report['machines_dropped'] == {'identical': 0, 'near': 1}
    assert report['traces'] == 58 and report['full_cells'] == 2 and report['empty_cells'] == 2
    assert report['machines_per_k'] == {'1': 1, '2': 1, '3': 1, '4': 1, '5': 0}
    assert sum(report['halves'].values()) == 58
    assert json.loads((tmp_path / 'reports/freeze.json').read_text()) == report
    assert json.loads((tmp_path / 'reports/summary.json').read_text()) == report
    assert {p.name for p in (tmp_path / 'reports').iterdir()} == {'freeze.json', 'summary.json'}
    assert {p.name for p in (tmp_path / 'sealed').iterdir()} == {S.REGISTRY_FILE, 'pairs_sealed.json'}
    S.declare(tmp_path / 'lock.json', 'A1')
    served = S.load_sealed(tmp_path / 'sealed', tmp_path / 'lock.json', 'exact', 0)
    assert len(served[S.REGISTRY_FILE]) == 58 and len(served[S.PAIRS_FILE]) == 1
    # A plausible full-cells-only freeze must fail the same aggregate contract.
    with monkeypatch.context() as m:
        freeze = STEP2.STEP.freeze
        def full_only(pool, c):
            from collections import Counter
            counts = Counter((r['machine'], r['k'], r['length']) for r in pool)
            return [r for r in freeze(pool, c) if counts[r['machine'], r['k'], r['length']] >= c]
        m.setattr(STEP2.STEP, 'freeze', full_only)
        STEP2.seal()
        with pytest.raises(AssertionError):
            assert json.loads(capsys.readouterr().out)['traces'] == 58

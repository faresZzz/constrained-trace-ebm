"""Fast R1 seeded checks: correct behavior and realistic counterexamples, FIT only."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from constrained_trace_ebm import bascule as B, features as F, jalon1, jalon1_r1 as R, option_e as E, train
from constrained_trace_ebm.config import PROPERTY_SLOTS, STATE_SLOTS
from constrained_trace_ebm.dataset import FIT, load_corpus
from constrained_trace_ebm.fsm import derive_states
from constrained_trace_ebm.model_v3 import StatefulEnergy, equality_marks

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope='module')
def data():
    corpus = load_corpus(ROOT / 'data/corpus_j1')
    old = json.loads((ROOT / 'data/corpus_j1/option_e.json').read_text())
    new = json.loads((ROOT / 'data/corpus_j1/option_e_r1.json').read_text())
    return corpus, old, new


@pytest.fixture
def inputs():
    g = torch.Generator().manual_seed(30)
    b, t = 100, 10
    event = torch.nn.functional.one_hot(torch.randint(6, (b, t), generator=g), 6).double()
    labels = torch.randint(2, (b, STATE_SLOTS, 6), generator=g).double()
    marginal = torch.nn.functional.one_hot(torch.randint(F.SINK_ROW, (b, t+1), generator=g), STATE_SLOTS).double()
    p = torch.zeros(b, PROPERTY_SLOTS, F.PROPERTY_SLOT_DIM, dtype=torch.float64)
    p[:, 0, 1] = 1
    p[:, 0, F._TRIGGER_OFFSET] = 1
    p[:, 0, F._RESPONSE_OFFSET] = 1
    p[:, 0, F._K_OFFSET] = 0.6
    p[:, 1, 0] = 1
    p[:, 1, F._PROPS_OFFSET:F._PROPS_OFFSET+2] = 1
    return dict(event_dist=event, step_mask=torch.ones(b,t,dtype=torch.float64), state_marginal=marginal,
                spec_labels=labels, spec_properties=p, slot_mask=torch.ones(b,PROPERTY_SLOTS,dtype=torch.float64),
                spec_transitions=torch.rand(b,STATE_SLOTS,6,STATE_SLOTS,generator=g,dtype=torch.float64))


def test_names_preserve_all_three_marks_and_trace_only_fails(inputs):
    perm = R.permutations(100, torch.Generator().manual_seed(1))
    def marks(x):
        return equality_marks(x['event_dist'],x['state_marginal'],x['spec_labels'],x['spec_properties'])
    assert torch.equal(marks(inputs), marks(R.rename(inputs,perm)))
    assert not torch.equal(marks(inputs), marks(R.rename(inputs,perm,rule_too=False)))
    # Event transitions receive the identical event permutation too.
    expected = inputs['spec_transitions'][0,:,perm[0][0],:]
    assert torch.equal(R.rename(inputs,perm)['spec_transitions'][0], expected)


@pytest.mark.parametrize('size',['S','L'])
def test_equality_invariance_and_plain_counterexample(inputs,size):
    torch.manual_seed(2)
    renamed = R.rename(inputs,R.permutations(100,torch.Generator().manual_seed(5)))
    model = StatefulEnergy(size,equality=True)
    assert torch.allclose(model(**inputs).energy,model(**renamed).energy,atol=1e-12,rtol=0)
    plain = StatefulEnergy(size)
    assert not torch.allclose(plain(**inputs).energy,plain(**renamed).energy)


@pytest.mark.parametrize('size',['s','l'])
def test_masked_controls_and_plain_dependencies(data,size):
    corpus,old,_ = data
    rows = jalon1.registry_rows(old['traces'],FIT,'fit')[:2]
    pairs = E.two_rule_pairs(corpus,rows)
    cache = train.FeatureCache(corpus,E.extra_specs(corpus,rows))
    torch.manual_seed(3)
    for suffix in ('','_khid','_blind'):
        arm = 'm3'+size+suffix
        model = train._build_model(arm)
        x = train._stack(cache,pairs,'positive',arm)
        y = train._stack(cache,pairs,'negative',arm)
        a,b = model(**x).energy,model(**y).energy
        assert torch.allclose(a,b,atol=1e-12,rtol=0) if suffix else not torch.allclose(a,b)
        if suffix:
            flat = np.repeat(a.detach().numpy()[:, None], len(E.GRID_MAIN), axis=1)
            assert not B.per_trace(flat, 0.5, [r['k_star'] for r in rows], E.GRID_MAIN)['right'].any()
        # A different rule at fixed k must disappear only in the blind control.
        if suffix == '_blind':
            assert not x['spec_properties'].any()
            # Masking an entirely different rule must still give the same energy.
            class ChangedRuleCache:
                def spec_features(self, sid):
                    f = cache.spec_features(sid)
                    return replace(f, properties=torch.rand_like(f.properties))
                def marginal(self, *args):
                    return cache.marginal(*args)
            masked = train._stack(ChangedRuleCache(), pairs, 'positive', arm)
            assert torch.equal(a, model(**masked).energy)
        else:
            changed = {**x,'spec_properties':x['spec_properties'].clone()}
            changed['spec_properties'][...,F._TRIGGER_OFFSET:F._RESPONSE_OFFSET] = 0
            assert not torch.allclose(a,model(**changed).energy)


def test_state_id_invariance_transition_blindness_and_sink_dependency(inputs):
    torch.manual_seed(8)
    model = StatefulEnergy('S')
    index = torch.arange(STATE_SLOTS)
    index[:F.SINK_ROW] = index[:F.SINK_ROW].flip(0)
    changed = {**inputs,'state_marginal':inputs['state_marginal'][...,index],
               'spec_labels':inputs['spec_labels'][:,index],
               'spec_transitions':torch.zeros_like(inputs['spec_transitions'])}
    energy = model(**inputs).energy
    assert torch.allclose(energy,model(**changed).energy,atol=1e-12,rtol=0)
    # Alter only the sink bit, keeping arrival labels fixed (sink labels zeroed).
    x = {**inputs,'spec_labels':inputs['spec_labels'].clone()}
    x['spec_labels'][:,F.SINK_ROW] = 0
    changed = {**x,'state_marginal':inputs['state_marginal'].clone()}
    changed['state_marginal'][:,1:,F.SINK_ROW] = 1
    assert not torch.allclose(model(**x).energy,model(**changed).energy)
    # An inconsistent state permutation must change arrival-label evidence.
    wrong = {**inputs,'state_marginal':inputs['state_marginal'][...,index]}
    assert not torch.allclose(energy,model(**wrong).energy)


@pytest.mark.parametrize('field',['trigger','response'])
def test_link_exact_ignored_swap_and_delay_only(data,field):
    corpus,old,_ = data
    fit = jalon1.registry_rows(old['traces'],FIT,'fit')
    swaps,_ = R.swapped_rows(corpus,fit[:200],field)
    assert swaps
    old_table = B.table(B.hand_energy(lambda r:r['original_k_star']),swaps,E.GRID_MAIN)
    new_table = B.table(B.hand_energy(lambda r:r['k_star']),swaps,E.GRID_MAIN)
    good = R.link([old_table],[new_table],[0.5],swaps)
    bad = R.link([old_table],[old_table],[0.5],swaps)
    assert good['J']['right']['mean'] == 1
    assert bad['J']['right']['mean'] == 0
    ks = [r['k_star'] for r in swaps]
    chosen = max(set(ks),key=ks.count)
    delay = np.tile([max(0,chosen-k) for k in E.GRID_MAIN],(len(swaps),1))
    measured = R.link([delay],[delay],[0.5],swaps)
    assert measured['J']['right']['mean'] == 0
    assert measured['swapped']['per_seed'][0] == B.best_delay_only(ks,E.GRID_MAIN)
    assert bad['swapped']['right']['mean'] < good['swapped']['right']['mean']


def test_count_and_gate_in_both_directions():
    rows = [dict(fsm_hash=str(m),cell=str(m),horizon=22,k_star=k) for m in range(3) for k in range(5,10)]
    exact = B.table(B.hand_energy(lambda r:r['k_star']),rows,E.GRID_MAIN)
    blind = np.zeros_like(exact)
    delta = R.count([exact]*3,[blind]*3,rows)
    negative = R.count([blind]*3,[exact]*3,rows)
    assert delta['low'] == 1 and negative['low'] == -1
    main = B.combined([[True]*len(rows)]*3,rows)
    links = {f:dict(J=main,swapped=main,delay_only_level=0.2) for f in ('trigger','response')}
    assert R.gate_r1(main,links,delta)['passes']
    assert not R.gate_r1(main,links,negative)['passes']
    bad_links = {**links,'response':{**links['response'],'delay_only_level':1}}
    assert not R.gate_r1(main,bad_links,delta)['passes']
    failed = B.combined([[False]*len(rows)]*3,rows)
    assert R.gate_r1(failed,links,delta)['sentence'] == 'H3: B'
    assert R.gate_r1(main,links,negative)['sentence'].startswith('Le modèle relie et compare')
    assert R.gate_r1(main,bad_links,negative)['sentence'].startswith('Le modèle compare un délai')
    assert R.gate_r1(main,bad_links,delta)['sentence'].startswith('Le modèle lit le délai')
    assert R.verdict_agreement(exact,exact,.5) == 1
    assert R.verdict_agreement(exact,-exact,.5) < 1


def test_fit_end_preserves_rows_and_all_rows_have_end_origin(data):
    corpus,old,new = data
    assert new['traces'][:len(old['traces'])] == old['traces']
    end = new['traces'][len(old['traces']):]
    assert end and {r['registry'] for r in end} == {'fit_end'}
    cells = {}
    for r in end:
        assert r['split'] == FIT
        spec = corpus.specs[r['spec_id']].spec
        prop,_ = E.split_rule(spec)
        assert E.k_star(prop,spec.fsm,derive_states(spec.fsm,r['events']),r['events']) == (r['k_star'],True)
        cells.setdefault((r['cell'],r['horizon'],r['k_star']),0)
        cells[r['cell'],r['horizon'],r['k_star']] += 1
    assert set(cells.values()) == {4}
    r = end[0]
    table = E.WalkTable(corpus.specs[r['spec_id']].spec,r['horizon'])
    seed = old['seed']
    wrong = E._rng(seed,r['cell'],'fit',str(r['horizon']),str(r['k_star']))
    E._distinct(table,r['k_star'],True,4,wrong)  # incorrectly consume the FIT stream
    damaged = E._distinct(table,r['k_star'],False,old['n_fit'],wrong)
    fit = [x['events'] for x in old['traces'] if x['registry']=='fit' and x['cell']==r['cell']
           and x['horizon']==r['horizon'] and x['k_star']==r['k_star']]
    assert [list(e) for e in damaged] != fit
    # A single changed pre-existing row is detected by the same preservation check.
    broken = [dict(x) for x in new['traces'][:len(old['traces'])]]
    broken[0] = {**broken[0],'k_star':-1}
    assert broken != old['traces']


def test_end_examples_and_fit_threshold_registry(data):
    corpus,old,new = data
    end = [r for r in new['traces'] if r['registry']=='fit_end'][:40]
    pairs = R.examples(corpus,end,machines={end[0]["fsm_hash"]})
    added = [p for p in pairs if p.tier=='e_end']
    assert added and any(p.negative_spec_id != p.spec_id for p in added)
    assert any(p.positive != p.negative for p in added)
    assert not any(p.tier in ('e_rules','e_traces') for p in pairs)
    assert jalon1.registry_rows(new['traces'],FIT,'fit') == jalon1.registry_rows(old['traces'],FIT,'fit')
    assert jalon1.registry_rows(new['traces'],FIT,'fit_end') != jalon1.registry_rows(old['traces'],FIT,'fit')


def test_training_checkpoint_pair_permutations_and_no_heldout(data,tmp_path):
    corpus,old,_ = data
    rows = jalon1.registry_rows(old['traces'],FIT,'fit')[:4]
    pairs = E.two_rule_pairs(corpus,rows)
    cache = train.FeatureCache(corpus,E.extra_specs(corpus,rows))
    checkpoint = tmp_path/'smoke.pt'
    model,curve = R.fit_model(corpus,rows,'m3s',pairs,1,cache=cache,checkpoint=checkpoint)
    payload, _, _, _, restored_loader = jalon1._load(ROOT / 'data/corpus_j1', ROOT / 'data/corpus_j1/option_e_r1.json', checkpoint)
    restored = train._build_model(payload['arm'])
    restored.load_state_dict(payload['state_dict'])
    assert curve[0]['fit_tiers']['e_rules']['n'] == len(pairs)
    x = train._stack(cache,pairs,'positive','m3s')
    assert torch.equal(model(**x).energy,restored(**x).energy)
    assert torch.equal(model(**x).energy,restored_loader(**x).energy)
    assert next(model.parameters()).dtype == torch.float64
    assert payload['best_dev_accuracy'] is None
    heldout = replace(pairs[0],fsm_hash=next(k for k,v in corpus.roots.items() if v.tuning_split != FIT))
    with pytest.raises(ValueError,match='FIT'):
        R.fit_model(corpus,rows,'m3s',[heldout],1)
    perm = R.permutations(len(pairs),torch.Generator().manual_seed(0))
    a,b = [R.rename(train._stack(cache,pairs,side,'m3s'),perm) for side in ('positive','negative')]
    assert torch.equal(a['event_dist'],b['event_dist'])
    assert torch.equal(a['spec_properties'][...,:F._K_OFFSET],b['spec_properties'][...,:F._K_OFFSET])


@pytest.mark.parametrize('field', ['trigger', 'response'])
def test_swapped_model_inputs_keep_the_trace_and_change_the_rule(data, field):
    corpus, old, _ = data
    rows = jalon1.registry_rows(old['traces'], FIT, 'fit')[:200]
    changed, _ = R.swapped_rows(corpus, rows, field)
    source = next(r for r in rows if r['spec_id'] == changed[0]['original_spec_id']
                  and r['events'] == changed[0]['events'])
    torch.manual_seed(9)
    model = StatefulEnergy('S')  # untrained; no dev or test energies
    original, swapped, kept = R.link_model(model, corpus, [source], 'm3s', field)
    assert original.shape == swapped.shape == (len(kept), 6)
    assert all(r['events'] == source['events'] and r['spec_id'] != source['spec_id'] for r in kept)
    assert not np.allclose(original, swapped)
    assert all(r['k_star'] != r['original_k_star'] for r in kept)
    # A field-blind control is exactly insensitive to those same swaps.
    blind = train._build_model('m3s_blind')
    a, b, _ = R.link_model(blind, corpus, [source], 'm3s_blind', field)
    assert np.array_equal(a, b)


def _write_r1_files(out, rows, swaps, arms):
    """Hand-written seed files in the layout of jalon1.evaluate and evaluate_links (FIT rows posing as dev)."""
    for arm, (main_fn, swap_fn) in arms.items():
        for seed in range(3):
            (out / f'eval_dev_{arm}_s{seed}.json').write_text(json.dumps({'arm': arm, 'seed': seed, 'theta': 0.5}))
            np.savez(out / f'eval_dev_{arm}_s{seed}.npz', main=B.table(main_fn, rows, E.GRID_MAIN))
            if swap_fn is None:
                continue
            arrays = {}
            for field, kept in swaps.items():
                arrays.update({f'{field}_original': B.table(B.hand_energy(lambda r: r['original_k_star']), kept, E.GRID_MAIN),
                               f'{field}_swapped': B.table(swap_fn, kept, E.GRID_MAIN),
                               f'{field}_fsm_hash': np.array([r['fsm_hash'] for r in kept]),
                               f'{field}_k_star': np.array([r['k_star'] for r in kept]),
                               f'{field}_original_k_star': np.array([r['original_k_star'] for r in kept])})
            np.savez(R.link_path(out, 'dev', arm, seed), **arrays)


def test_combine_r1_wiring_in_both_directions(data, tmp_path):
    corpus, _, new = data
    fit = [r for r in jalon1.registry_rows(new['traces'], FIT, 'fit') if 5 <= r['k_star'] <= 9]
    cells = sorted({r['cell'] for r in fit})[::18]
    seen, rows = {}, []
    for r in fit:  # 15 whole cells, 2 traces per (horizon, k*): neighbouring k* exist for the count contrast
        key = (r['cell'], r['horizon'], r['k_star'])
        if r['cell'] in cells and seen.setdefault(key, 0) < 2:
            seen[key] += 1
            rows.append({**r, 'split': 'dev', 'registry': 'main'})  # FIT rows posing as dev: no dev read
    assert len({r['fsm_hash'] for r in rows}) > 10 and any(r['k_star'] in (7, 8) for r in rows)
    option = tmp_path / 'option.json'
    option.write_text(json.dumps({'traces': rows}))
    swaps = {f: R.swapped_rows(corpus, rows, f)[0] for f in R.FIELDS}
    judge, zero = B.hand_energy(lambda r: r['k_star']), (lambda r, k: 0.0)
    ignores = B.hand_energy(lambda r: r['original_k_star'])  # keeps the original rule: blind to the swap
    _write_r1_files(tmp_path, rows, swaps, {'m3s': (judge, ignores), 'm3l': (judge, judge),
                                            'm3s_blind': (zero, None), 'm3l_blind': (zero, None)})
    out = R.combine_r1(option, tmp_path)
    good, bad = out['arms']['m3l'], out['arms']['m3s']
    assert good['gate']['passes'] and good['gate']['sentence'].startswith('Le modèle lit la règle')
    assert good['link']['trigger']['J']['right']['mean'] == 1 == good['count_minus_blind']['mean']
    assert not bad['gate']['passes'] and not bad['gate']['link']['passes']
    assert bad['link']['response']['J']['right']['mean'] == 0
    assert out['kept'] == 'm3l'  # the smaller size fails, so the larger one is kept
    # A blind control equal to the model: no counting gain, the count clause fails.
    other = tmp_path / 'same'
    other.mkdir()
    _write_r1_files(other, rows, swaps, {'m3s': (judge, judge), 'm3s_blind': (judge, None)})
    same = R.combine_r1(option, other)
    assert same['arms']['m3s']['count_minus_blind']['mean'] == 0 and not same['arms']['m3s']['gate']['passes']
    assert same['kept'] is None
    # Both sizes pass: the smaller one is kept.
    both = tmp_path / 'both'
    both.mkdir()
    _write_r1_files(both, rows, swaps, {a: f for a, f in (('m3s', (judge, judge)), ('m3l', (judge, judge)),
                                                          ('m3s_blind', (zero, None)), ('m3l_blind', (zero, None)))})
    assert R.combine_r1(option, both)['kept'] == 'm3s'
    # Seeds that disagree on the retained swaps are refused, not silently averaged.
    broken = dict(np.load(R.link_path(tmp_path, 'dev', 'm3l', 2)))
    broken['trigger_k_star'] = broken['trigger_k_star'][::-1].copy()
    np.savez(R.link_path(tmp_path, 'dev', 'm3l', 2), **broken)
    with pytest.raises(ValueError, match='other trigger swaps'):
        R.combine_r1(option, tmp_path)

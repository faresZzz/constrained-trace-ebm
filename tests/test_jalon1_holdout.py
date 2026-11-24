"""Held-out couples (option A): each check passes on the real code and fails on a realistic wrong version. FIT only."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from constrained_trace_ebm import bascule as B, jalon1, jalon1_holdout as H, jalon1_r1 as R, option_e as E, train
from constrained_trace_ebm.dataset import FIT, load_corpus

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
    rows = json.loads((ROOT / 'data/corpus_j1/option_e.json').read_text())['traces']
    fit = jalon1.registry_rows(rows, FIT, 'fit')[:300]
    cache = train.FeatureCache(corpus, E.extra_specs(corpus, fit))
    return corpus, fit, cache


def wrong_inverse(t, r, permutation):
    """A realistic slip: read the permutation forward instead of inverting it."""
    pe, pp = permutation
    return pe.gather(-1, t.reshape(-1, 1)).squeeze(-1), pp.gather(-1, r.reshape(-1, 1)).squeeze(-1)


class ShowsHeld(torch.nn.Module):
    """A fake model whose energy is 1 when the rule it is shown carries a held couple, else 0."""
    def forward(self, **x):
        return SimpleNamespace(energy=H.shows_held(x['spec_properties']).double())


def pairs_of(corpus, rows):
    """Two-rule pairs of a single length, so one batch stacks."""
    pairs = E.two_rule_pairs(corpus, rows)
    return [p for p in pairs if p.length == pairs[0].length]


def test_held_is_one_couple_per_trigger_and_per_response():
    assert len(H.HELD) == 6
    assert sorted(t for t, _ in H.HELD) == list(range(6)) and sorted(r for _, r in H.HELD) == list(range(6))


def test_renamed_couple_is_where_rename_puts_it(data, monkeypatch):
    corpus, fit, cache = data
    x = train._stack(cache, pairs_of(corpus, fit[:64]), 'positive', 'm3s')
    perm = R.permutations(x['spec_properties'].shape[0], torch.Generator().manual_seed(3))
    has, t, r = H.visible_couples(x['spec_properties'])
    has2, t2, r2 = H.visible_couples(R.rename(x, perm)['spec_properties'])
    assert torch.equal(has, has2) and has.any()
    s = t.shape[1]
    big = (perm[0].repeat_interleave(s, 0), perm[1].repeat_interleave(s, 0))
    vt, vr = H.renamed_couple(t.reshape(-1), r.reshape(-1), big)
    m = has.reshape(-1)
    assert torch.equal(vt[m], t2.reshape(-1)[m]) and torch.equal(vr[m], r2.reshape(-1)[m])
    wt, wr = wrong_inverse(t.reshape(-1), r.reshape(-1), big)
    assert not (torch.equal(wt[m], t2.reshape(-1)[m]) and torch.equal(wr[m], r2.reshape(-1)[m]))


def test_avoiding_hides_every_held_couple_and_plain_draws_do_not(data, monkeypatch):
    corpus, fit, cache = data
    pairs = pairs_of(corpus, fit)
    sides = [train._stack(cache, pairs[:256], s, 'm3s') for s in ('positive', 'negative')]
    g = torch.Generator().manual_seed(5)
    perm = H.avoiding(sides, g)
    assert not any(H.shows_held(R.rename(x, perm)['spec_properties']).any() for x in sides)
    plain = R.permutations(sides[0]["spec_properties"].shape[0], torch.Generator().manual_seed(5))
    assert H.shows_held(R.rename(sides[0], plain)['spec_properties']).float().mean() > 0.08  # about 1/6
    monkeypatch.setattr(H, 'renamed_couple', wrong_inverse)
    perm = H.avoiding(sides, torch.Generator().manual_seed(5))
    assert H.shows_held(R.rename(sides[0], perm)['spec_properties']).any()


@pytest.mark.parametrize('want', ['held', 'seen'])
def test_targeted_shows_the_asked_couple(data, monkeypatch, want):
    corpus, fit, cache = data
    rows = fit[:120]
    couples = [[H.couple_of(corpus.specs[r['spec_id']].spec)] for r in rows]
    perm = H.targeted(couples, [[want]] * len(rows), torch.Generator().manual_seed(7))
    table = H.renamed_model_table(ShowsHeld(), cache, corpus, rows, E.GRID_MAIN, 'm3s', perm)
    assert (table == (1.0 if want == 'held' else 0.0)).all()
    monkeypatch.setattr(H, 'renamed_couple', wrong_inverse)
    perm = H.targeted(couples, [[want]] * len(rows), torch.Generator().manual_seed(7))
    monkeypatch.undo()
    table = H.renamed_model_table(ShowsHeld(), cache, corpus, rows, E.GRID_MAIN, 'm3s', perm)
    assert not (table == (1.0 if want == 'held' else 0.0)).all()


def test_renamed_table_really_renames(data):
    corpus, fit, cache = data
    rows = fit[:120]
    couples = [[H.couple_of(corpus.specs[r['spec_id']].spec)] for r in rows]
    perm = H.targeted(couples, [['held']] * len(rows), torch.Generator().manual_seed(9))
    identity = (torch.arange(6).repeat(len(rows), 1), torch.arange(6).repeat(len(rows), 1))
    renamed = H.renamed_model_table(ShowsHeld(), cache, corpus, rows, E.GRID_MAIN, 'm3s', perm)
    not_renamed = H.renamed_model_table(ShowsHeld(), cache, corpus, rows, E.GRID_MAIN, 'm3s', identity)
    expected = np.array([float(tuple(c[0]) in H.HELD) for c in couples])
    assert renamed.mean() == 1.0 and expected.mean() < 1
    assert (not_renamed == expected[:, None]).all()


def test_fit_model_never_shows_a_held_couple_and_plain_training_does(data, monkeypatch):
    corpus, fit, cache = data
    rows = fit[:40]
    pairs = pairs_of(corpus, rows)
    seen = []
    real = train._build_model

    class Recording(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = real('m3s')
        def forward(self, **x):
            if self.training:
                seen.append(bool(H.shows_held(x['spec_properties']).any()))
            return self.inner(**x)

    monkeypatch.setattr(train, '_build_model', lambda arm: Recording())
    R.fit_model(corpus, rows, 'm3s', pairs, 8, cache=cache, held=H.HELD)
    assert seen and not any(seen)
    seen.clear()
    R.fit_model(corpus, rows, 'm3s', pairs, 8, cache=cache)
    assert any(seen)


def test_measure_separates_a_couple_table_from_a_reader(data):
    corpus, fit, _ = data
    rows = fit
    exact = B.table(B.hand_energy(lambda r: r['k_star']), rows, E.GRID_MAIN)
    shifted = B.table(B.hand_energy(lambda r: r['k_star'], shift=1), rows, E.GRID_MAIN)
    reader = H.measure({'held': [exact], 'seen': [exact]}, [0.5], rows)
    table = H.measure({'held': [shifted], 'seen': [exact]}, [0.5], rows)
    assert reader['held']['right']['mean'] == 1 and reader['held_minus_seen']['mean'] == 0
    assert table['held']['right']['mean'] == 0 and table['held_minus_seen']['mean'] == -1
    swaps, _ = R.swapped_rows(corpus, rows[:200], 'trigger')
    old = B.table(B.hand_energy(lambda r: r['original_k_star']), swaps, E.GRID_MAIN)
    new = B.table(B.hand_energy(lambda r: r['k_star']), swaps, E.GRID_MAIN)
    good = H.measure_link({'held': [old], 'seen': [old]}, {'held': [new], 'seen': [new]}, [0.5], swaps)
    bad = H.measure_link({'held': [old], 'seen': [old]}, {'held': [old], 'seen': [new]}, [0.5], swaps)
    assert good['held']['right']['mean'] == 1 and good['held_minus_seen']['mean'] == 0
    assert bad['held']['right']['mean'] == 0 and bad['held_minus_seen']['mean'] == -1

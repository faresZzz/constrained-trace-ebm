"""Energy maps: enumerated normal cases and realistic defects (rule 31)."""

from types import SimpleNamespace

import numpy as np

from constrained_trace_ebm.exact import dp
from tests.exact import bruteforce as BF, harness

PROBES = (0.25, 0.5, 1., 2., 4., 6.)


def counts(impl):
    rows = impl.carte.toy_map()['traces']
    assert len(rows) == 729
    assert sum(r['valid'] for r in rows) == 44
    assert abs(np.log(sum(r['valid'] for r in rows)) - 3.78) < .005
    assert [sum(r['d_opt'] == d for r in rows) for d in (1, 2, 3)] == [275, 349, 61]
    assert sum(not r['valid'] and r['N_opt'] >= 2 for r in rows) == 468
    sat = BF.sat_set(BF.toy_valid, BF.TOY_EVENTS, 6)
    for r in rows:
        assert r['valid'] == BF.toy_valid(r['trace'])
        assert (r['d_opt'], r['N_opt']) == BF.d_opt(tuple(r['trace']), sat)


def _neighbours(data):
    idx = {tuple(r['trace']): i for i, r in enumerate(data['traces'])}
    return [[idx[a] for a in BF.neighbours(tuple(r['trace']), data['alphabet'])] for r in data['traces']]


def conf(impl):
    data = impl.carte.toy_map()
    rows, ns = data['traces'], _neighbours(data)
    strict = plateau = 0
    for i, r in enumerate(rows):
        assert r['E_conf'] == _conf(tuple(r['trace']))
        if not r['valid']:
            lo = min(rows[j]['E_conf'] for j in ns[i])
            strict += lo > r['E_conf']
            plateau += lo == r['E_conf']
    assert (strict, plateau) == (0, 8)


def _conf(a):
    state, refused = BF.TOY_INITIAL, 0
    for e in a:
        nxt = BF.toy_step(state, e)
        if nxt is None:
            refused += 1
        else:
            state = nxt
    return refused


def beta(impl):
    data = impl.carte.toy_map(PROBES)
    rows, ns = data['traces'], _neighbours(data)
    sat = [tuple(r['trace']) for r in rows if r['valid']]
    for i, r in enumerate(rows):
        for k, b in enumerate(PROBES):
            assert abs(r['E_beta'][k] - BF.e_beta(tuple(r['trace']), sat, b)) < 1e-10
            if not r['valid']:
                assert min(rows[j]['E_beta'][k] for j in ns[i]) < r['E_beta'][k] - 1e-10


def descents(impl):
    data = impl.carte.toy_map()
    rows = data['traces']
    ns = _neighbours(data)
    for i, r in enumerate(rows):
        p = r['greedy']['d_opt']
        assert p[0] == i and len(p) - 1 == r['d_opt'] and rows[p[-1]]['valid']
        for key, paths in [('E_conf', [r['greedy']['E_conf']]), ('d_opt', [p]),
                           ('E_beta', r['greedy']['E_beta'])]:
            for k, path in enumerate(paths):
                value = lambda j: rows[j][key][k] if key == 'E_beta' else rows[j][key]
                assert path[0] == i
                for a, b in zip(path, path[1:]):
                    assert not rows[a]['valid']
                    assert b in ns[a] and value(b) < value(a)
                    assert value(b) <= min(value(j) for j in ns[a]) + 1e-10
                assert rows[path[-1]]['valid'] or min(value(j) for j in ns[path[-1]]) >= value(path[-1]) - 1e-10


def rounds(impl):
    data = impl.carte.toy_map()
    rows = data['traces']
    assert np.allclose(data['betas'], np.geomspace(.1, 10, 41))
    for i, r in enumerate(rows):
        assert len(r['r1']) == 41
        for p in r['r1']:
            assert p[0] == i and rows[p[-1]]['valid']
            changes = []
            for a, b in zip(p, p[1:]):
                ts = [t for t, (x, y) in enumerate(zip(rows[a]['trace'], rows[b]['trace'])) if x != y]
                assert len(ts) == 1
                changes += ts
            assert changes == sorted(set(changes))


def grid(impl):
    data = impl.carte.toy_map()
    g = data['grid']
    assert len(g) == 27 and all(len(r) == 27 for r in g)
    assert sorted(i for r in g for i in r) == list(range(729))
    for y in range(27):
        for x in range(27):
            a = data['traces'][g[y][x]]['trace']
            assert a == data['rows'][y] + data['cols'][x]
            for v, u in ((y + 1, x), (y, x + 1)):
                if v < 27 and u < 27:
                    assert BF.hamming(a, data['traces'][g[v][u]]['trace']) == 1


def cube(impl):
    data = impl.carte.cube()
    rows = data['traces']
    assert {tuple(r['trace']) for r in rows} == set(BF.all_traces(('0', '1'), 3))
    sat = [tuple(s) for s in ('100', '010', '001')]
    for k, b in enumerate((.5, 2.)):
        assert [r['trace'] for r in rows if r['valleys'][k]] == ([list('000')] if k == 0 else [])
        for r in rows:
            assert abs(r['E_beta'][k] - BF.e_beta(tuple(r['trace']), sat, b)) < 1e-10


def cut(impl):
    # Fixed outer positions ensure the cut is a product law on exactly two coordinates.
    A = dp.from_traces([tuple('0010'), tuple('0100')], ('1', '0'))
    inst = SimpleNamespace(instance_id='two-doors', start_events=tuple('0000'), d_opt=1)
    data = impl.carte.cut(A, inst, n=9)
    p = np.array([[0 if e is None else np.exp(-e) for e in row] for row in data['energy']])
    assert p.shape == (9, 9) and (data['t1'], data['t2']) == (2, 1)
    assert data['repair1'] == list('0010') and data['repair2'] == list('0100')
    assert data['events'] == [['0', '1'], ['0', '1']]
    for y, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
        a = list(inst.start_events)
        a[data['t1']] = data['events'][0][v]
        a[data['t2']] = data['events'][1][y]
        assert p[-1 if y else 0, -1 if v else 0] == float(A.accepts(a))
    assert np.array_equal(p[[0, 0, -1, -1], [0, -1, 0, -1]], [0, 1, 1, 0])
    for y, v in enumerate(data['u']):
        for x, u in enumerate(data['u']):
            interpolation = (1-u)*(1-v)*p[0, 0] + u*(1-v)*p[0, -1] + (1-u)*v*p[-1, 0] + u*v*p[-1, -1]
            assert abs(p[y, x] - interpolation) < 1e-9
            assert abs(p[y, x] - (u + v - 2*u*v)) < 1e-9


def selection(impl):
    first = dp.from_traces([tuple('001'), tuple('010'), tuple('100')], ('0', '1'))
    fallback = dp.from_traces([tuple('101'), tuple('110')], ('0', '1'))
    single = dp.from_traces([tuple('100')], ('0', '1'))
    def inst(name, d):
        return SimpleNamespace(instance_id=name, spec_id=name, start_events=tuple('000'), d_opt=d)
    a, b, c = inst('z-first', 1), inst('a-fallback', 2), inst('b-single', 1)
    specs = {a.spec_id: first, b.spec_id: fallback, c.spec_id: single}
    _, chosen = impl.carte.pick_cut_instance([b, a, c], specs)
    assert chosen.instance_id == a.instance_id
    _, chosen = impl.carte.pick_cut_instance([c, b], specs)
    assert chosen.instance_id == b.instance_id
    data = impl.carte.cut(fallback, chosen, n=3)
    assert data['fallback'] and data['d_opt'] == 2


CHECKS = {
    'selection': (selection, ['carte_pick_by_id_only']),
    'counts': (counts, ['carte_deadline_three']),
    'conf': (conf, ['carte_stop_first']),
    'beta': (beta, ['carte_hard_beta']),
    'descents': (descents, ['carte_no_valid_stop']),
    'rounds': (rounds, ['carte_round_identity']),
    'grid': (grid, ['carte_plain_order']),
    'cube': (cube, ['carte_cube_hard']),
    'cut': (cut, ['carte_cut_same_weight']),
}

test_real, test_reference_passes, test_mutant_fails = harness.three_way(CHECKS, needs=('carte',))


# --- Self-contained page: Captain's viewer has no network, so a CDN <script src> left Plotly undefined.

from html.parser import HTMLParser

import pytest

from constrained_trace_ebm.exact import carte as _carte

_CDN = '<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>'


def standalone(html):
    """The page loads nothing from outside and defines Plotly inline, before the drawing script."""
    class Tags(HTMLParser):  # script bodies are raw text here, so URLs inside Plotly's code are not tags
        def handle_starttag(self, tag, attrs):
            self.links += [v for k, v in attrs if k in ('src', 'href') and v and not v.startswith(('#', 'data:'))]
            self.inside = tag == 'script'
        def handle_endtag(self, tag):
            self.inside = False
        def handle_data(self, data):
            if self.inside:
                self.scripts.append(data)
    t = Tags(); t.links, t.scripts, t.inside = [], [], False
    t.feed(html)
    assert t.links == [], t.links
    assert html.count('\ufffd') == 0  # a raw U+FFFD makes the page look corrupted to publishing tools
    assert len(t.scripts) == 2 and t.scripts[0].lstrip().startswith('/**\n* plotly.js v2.35.2')
    assert 'Plotly.react' in t.scripts[1] and '"probe":1' in t.scripts[1]


def map_labels_fit(html):
    """Big map: 'req/ack/tick' tick labels and axis titles were clipped by the fixed 75 px margin."""
    for axis in ("l.xaxis={title:'Derniers", "l.yaxis={title:'Premiers"):
        start = html.index(axis)
        assert 'automargin:true' in html[start:html.index('};', start)], axis


def test_page_standalone():
    standalone(_carte.page('{"probe":1}'))


def test_map_labels_fit():
    map_labels_fit(_carte.page('{}'))


def test_map_labels_clipped_fails():
    clipped = _carte.page('{}').replace(',automargin:true}', '}')
    with pytest.raises(AssertionError):
        map_labels_fit(clipped)


def test_page_raw_fffd_fails():
    raw = _carte.page('{"probe":1}').replace('\\ufffd', '\ufffd')
    with pytest.raises(AssertionError):
        standalone(raw)


def test_page_cdn_fails():
    # The pre-fix page: same template, Plotly fetched from cdnjs.
    old = _carte._HTML.replace('<script>__PLOTLY__</script>', _CDN).replace('__DATA__', '{"probe":1}')
    with pytest.raises(AssertionError):
        standalone(old)


def image_button(html):
    # La visionneuse claude.ai bloque le téléchargement natif de Plotly : le bouton passe par la capacité downloads.
    assert "modeBarButtonsToRemove:['toImage']" in html
    assert "claude.use('downloads')" in html and 'd.save(' in html


def test_page_image_button_uses_downloads():
    image_button(_carte.page('{"probe":1}'))


def test_page_native_image_button_fails():
    # La page d'avant : le bouton natif de Plotly, inactif dans la visionneuse.
    old = _carte.page('{"probe":1}').split('\n')
    old = '\n'.join('const opts={responsive:true,displaylogo:false};' if l.startswith('const opts=') else l
                    for l in old if not l.startswith('const saveBtn=') and 'capacité downloads' not in l)
    with pytest.raises(AssertionError):
        image_button(old)

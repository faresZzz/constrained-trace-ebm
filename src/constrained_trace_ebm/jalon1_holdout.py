"""Held-out couples (option A, after jalon 1; reported, not a gate).

The bench has 6 events and 6 propositions: the 36 (trigger, response) couples are all in FIT, so a passing
M3 could have learned "equality of names" or a 36-cell table of couples. Here M3-S trains with names shuffled
as in R1, but six couples are never *visible* to the network: every training permutation that would show one,
on either side of a pair, is drawn again. HELD is one couple per trigger and one per response, so each trigger
and each response is still seen with five partners.

Evaluation renames each dev trace (a permutation of the names is a symmetry of the judge, statement 5 of R1):
under "held" its visible couple is a held one, under "seen" a seen one, the same trace both times. Thresholds
are frozen on FIT under seen names only. Nothing here reads test_structural.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from constrained_trace_ebm import bascule, features as F, jalon1, jalon1_r1 as R, option_e as E, train
from constrained_trace_ebm.dataset import DEV, FIT

HELD = tuple((i, (i + 1) % F.N_EVENTS) for i in range(F.N_EVENTS))  # visible (trigger index, response index)
ARM = 'm3s'
OUT = Path('results/jalon1/holdout')
_MAX_DRAWS = 200


def held_table(held=HELD):
    table = torch.zeros(F.N_EVENTS, F.N_ATOMIC_PROPS, dtype=torch.bool)
    for t, r in held:
        table[t, r] = True
    return table


def visible_couples(props):
    """Per slot of `spec_properties` [B, S, D]: (has a couple, trigger index, response index)."""
    trig = props[..., F._TRIGGER_OFFSET:F._RESPONSE_OFFSET]
    resp = props[..., F._RESPONSE_OFFSET:F._K_OFFSET]
    has = (trig.sum(-1) == 1) & (resp.sum(-1) == 1)
    return has, trig.argmax(-1), resp.argmax(-1)


def shows_held(props, held=HELD):
    """[B] bool: some slot of the example shows a held couple to the network."""
    has, t, r = visible_couples(props)
    return (has & held_table(held)[t, r]).any(-1)


def renamed_couple(t, r, permutation):
    """Where `rename` puts corpus indices (t, r): new column j holds old column perm[j], so j = argsort(perm)[old]."""
    pe, pp = permutation
    return pe.argsort(-1).gather(-1, t.reshape(-1, 1)).squeeze(-1), pp.argsort(-1).gather(-1, r.reshape(-1, 1)).squeeze(-1)


def avoiding(sides, generator, held=HELD):
    """One permutation per example, shared by the pair sides, under which no side shows a held couple."""
    b = sides[0]['spec_properties'].shape[0]
    pe, pp = R.permutations(b, generator)
    table = held_table(held)
    for _ in range(_MAX_DRAWS):
        bad = torch.zeros(b, dtype=torch.bool)
        for x in sides:
            has, t, r = visible_couples(x['spec_properties'])
            vt, vr = renamed_couple(t.reshape(-1), r.reshape(-1), (pe.repeat_interleave(t.shape[1], 0),
                                                                    pp.repeat_interleave(t.shape[1], 0)))
            bad |= (has & table[vt, vr].reshape(t.shape)).any(-1)
        if not bad.any():
            return pe, pp
        pe[bad], pp[bad] = R.permutations(int(bad.sum()), generator)
    raise RuntimeError('avoiding: no permutation hides the held couples')


def couple_of(spec):
    prop, _ = E.split_rule(spec)
    return F._EVENT_INDEX[prop.trigger], F._PROP_INDEX[prop.response]


def targeted(couples, wants, generator, held=HELD):
    """One permutation per row such that each of the row's corpus couples is visibly 'held' or 'seen' as asked.

    `couples[i]` is a list of (t, r) corpus indices, `wants[i]` the matching list of 'held' / 'seen'."""
    table = held_table(held)
    n = len(couples)
    pe, pp = R.permutations(n, generator)
    for _ in range(_MAX_DRAWS):
        bad = []
        for i in range(n):
            for (t, r), want in zip(couples[i], wants[i]):
                vt, vr = renamed_couple(torch.tensor([t]), torch.tensor([r]), (pe[i:i+1], pp[i:i+1]))
                if bool(table[vt, vr]) != (want == 'held'):
                    bad.append(i)
                    break
        if not bad:
            return pe, pp
        idx = torch.tensor(bad)
        pe[idx], pp[idx] = R.permutations(len(bad), generator)
    raise RuntimeError('targeted: no permutation gives the asked couples')


def renamed_model_table(model, cache, corpus, rows, grid, arm, permutation, batch_size=64):
    """`bascule.model_table`, each trace renamed by its own row of `permutation` at every deadline."""
    pe, pp = permutation
    items = bascule.registry_items(corpus, rows, grid)
    out = np.full((len(rows), len(grid)), np.nan)
    by_length = {}
    for item in items:
        by_length.setdefault(item[1].length, []).append(item)
    model.eval()
    with torch.no_grad():
        for group in by_length.values():
            for start in range(0, len(group), batch_size):
                chunk = group[start:start + batch_size]
                rows_i = torch.tensor([i for (i, _), _ in chunk])
                x = R.rename(train._stack(cache, [p for _, p in chunk], 'positive', arm), (pe[rows_i], pp[rows_i]))
                for ((i, j), _), e in zip(chunk, model(**x).energy.tolist()):
                    out[i, j] = e
    return out


def run(corpus_dir, option_e_path, steps, out_dir, seed=0):
    """Train M3-S on FIT with the held couples never visible; final checkpoint, as R1."""
    from constrained_trace_ebm.dataset import load_corpus
    corpus = load_corpus(corpus_dir)
    rows = [r for r in json.loads(Path(option_e_path).read_text())['traces'] if r['split'] == FIT]
    training = R.examples(corpus, rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f'progress_held_s{seed}.jsonl').open('w') as stream:
        def log(point):
            stream.write(json.dumps(point) + '\n')
            stream.flush()
        _, curve = R.fit_model(corpus, rows, ARM, training, steps, seed=seed, held=HELD,
                               checkpoint=out_dir / f'{ARM}_held_s{seed}.pt', log=log)
    report = {'arm': ARM, 'held': HELD, 'steps': steps, 'seed': seed, 'n_train': len(training),
              'final': curve[-1], 'selection': 'final_fit_only'}
    (out_dir / f'{ARM}_held_s{seed}_{steps}.json').write_text(json.dumps(report, indent=1) + '\n')
    return report


# ---------------------------------------------------------------------------
# Measures: written and seeded both ways before any dev reading of the held-out model.
# ---------------------------------------------------------------------------

def measure(tables, thetas, rows, grid=E.GRID_MAIN):
    """`tables[cond]` = one energy table per seed, cond in ('held', 'seen'), the same traces in both.
    Right switch per condition (machine bootstrap) and held minus seen, paired on the traces."""
    k_stars = [r['k_star'] for r in rows]
    rights = {c: [bascule.per_trace(t, th, k_stars, grid)['right'] for t, th in zip(tables[c], thetas)]
              for c in ('held', 'seen')}
    return {'held': bascule.combined(rights['held'], rows), 'seen': bascule.combined(rights['seen'], rows),
            'held_minus_seen': bascule.paired(bascule.seed_mean(rights['held']), bascule.seed_mean(rights['seen']), rows)}


def measure_link(original, swapped, thetas, rows, grid=E.GRID_MAIN):
    """J (right under the original and the swapped rule) per condition, and held minus seen on the same swaps."""
    joint = {}
    for c in ('held', 'seen'):
        joint[c] = [bascule.per_trace(o, th, [r['original_k_star'] for r in rows], grid)['right']
                    & bascule.per_trace(s, th, [r['k_star'] for r in rows], grid)['right']
                    for o, s, th in zip(original[c], swapped[c], thetas)]
    return {'held': bascule.combined(joint['held'], rows), 'seen': bascule.combined(joint['seen'], rows),
            'held_minus_seen': bascule.paired(bascule.seed_mean(joint['held']), bascule.seed_mean(joint['seen']), rows),
            'n_swaps': len(rows)}


def _swap_setup(corpus, rows, field):
    changed, specs = R.swapped_rows(corpus, rows, field)
    original = [{**r, 'spec_id': r['original_spec_id'], 'k_star': r['original_k_star']} for r in changed]
    from types import SimpleNamespace
    view = SimpleNamespace(specs={**corpus.specs, **{sid: SimpleNamespace(spec=s) for sid, s in specs.items()}})
    return changed, original, view, train.FeatureCache(corpus, E.extra_specs(view, changed + original))


def evaluate_seed(corpus, rows_all, cache, checkpoint, seed_eval=0):
    """One checkpoint: FIT threshold under seen names, dev main under held / seen names, swaps likewise."""
    payload = torch.load(checkpoint, weights_only=False, map_location='cpu')
    model = train._build_model(payload['arm'])
    model.load_state_dict(payload['state_dict'])
    g = torch.Generator().manual_seed(seed_eval)
    fit = jalon1.registry_rows(rows_all, FIT, 'fit')
    perm = targeted([[couple_of(corpus.specs[r['spec_id']].spec)] for r in fit], [['seen']] * len(fit), g)
    energy_fit = renamed_model_table(model, cache, corpus, fit, E.SEEN_DELAYS, payload['arm'], perm)
    theta = bascule.threshold(energy_fit, bascule.truth([r['k_star'] for r in fit], E.SEEN_DELAYS))
    main = jalon1.registry_rows(rows_all, DEV, 'main')
    out = {'theta': theta, 'main': {}, 'link': {}}
    for cond in ('held', 'seen'):
        perm = targeted([[couple_of(corpus.specs[r['spec_id']].spec)] for r in main], [[cond]] * len(main), g)
        out['main'][cond] = renamed_model_table(model, cache, corpus, main, E.GRID_MAIN, payload['arm'], perm)
    for field in R.FIELDS:
        changed, original, view, swap_cache = _swap_setup(corpus, main, field)
        pairs = [[couple_of(view.specs[o['spec_id']].spec), couple_of(view.specs[c['spec_id']].spec)]
                 for o, c in zip(original, changed)]
        out['link'][field] = {'rows': changed}
        for cond, wants in (('held', ['seen', 'held']), ('seen', ['seen', 'seen'])):
            perm = targeted(pairs, [wants] * len(pairs), g)
            out['link'][field][cond] = (
                renamed_model_table(model, swap_cache, view, original, E.GRID_MAIN, payload['arm'], perm),
                renamed_model_table(model, swap_cache, view, changed, E.GRID_MAIN, payload['arm'], perm))
    return out


def evaluate(corpus_dir, option_e_path, checkpoints, out_path):
    """Every seed of one model, then the measures; tables saved beside the summary."""
    from constrained_trace_ebm.dataset import load_corpus
    corpus = load_corpus(corpus_dir)
    rows_all = json.loads(Path(option_e_path).read_text())['traces']
    cache = train.FeatureCache(corpus, E.extra_specs(corpus, rows_all))
    runs = [evaluate_seed(corpus, rows_all, cache, c) for c in checkpoints]
    main = jalon1.registry_rows(rows_all, DEV, 'main')
    thetas = [r['theta'] for r in runs]
    summary = {'checkpoints': [str(c) for c in checkpoints], 'held': HELD, 'thetas': thetas,
               'compare': measure({c: [r['main'][c] for r in runs] for c in ('held', 'seen')}, thetas, main),
               'link': {}}
    arrays = {f'main_{c}_s{i}': r['main'][c] for i, r in enumerate(runs) for c in ('held', 'seen')}
    for field in R.FIELDS:
        rows = runs[0]['link'][field]['rows']
        summary['link'][field] = measure_link({c: [r['link'][field][c][0] for r in runs] for c in ('held', 'seen')},
                                              {c: [r['link'][field][c][1] for r in runs] for c in ('held', 'seen')},
                                              thetas, rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out_path.with_suffix('.npz'), **arrays)
    return summary


def main(argv):
    if argv[0] == 'train':  # train corpus option_e steps out_dir seed
        print(json.dumps(run(Path(argv[1]), Path(argv[2]), int(argv[3]), Path(argv[4]), int(argv[5]))['final']))
    elif argv[0] == 'evaluate':  # evaluate corpus option_e out.json ckpt...
        s = evaluate(Path(argv[1]), Path(argv[2]), [Path(a) for a in argv[4:]], Path(argv[3]))
        print(json.dumps({'compare': s['compare'], 'link': s['link']}, indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])

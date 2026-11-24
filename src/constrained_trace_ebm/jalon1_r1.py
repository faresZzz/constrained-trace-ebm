"""R1 data, name permutations, measures and FIT-only training.

No function in the training path evaluates a dev or structural-test registry.
Evaluation callers retain jalon1.read_once responsibility for test_structural.
"""

import json
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from constrained_trace_ebm import bascule, features as F, jalon1, option_e as E, train
from constrained_trace_ebm.dataset import DEV, FIT
from constrained_trace_ebm.fsm import EVENTS, ATOMIC_PROPS, derive_states
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.losses import margin_loss


def permutations(batch, generator):
    """One event and one proposition permutation per example, shared by pair sides."""
    return (torch.rand(batch, F.N_EVENTS, generator=generator).argsort(-1),
            torch.rand(batch, F.N_ATOMIC_PROPS, generator=generator).argsort(-1))


def rename(inputs, permutation, rule_too=True):
    """Rename input columns consistently, without recomputing state marginals."""
    pe, pp = permutation
    out = dict(inputs)
    def columns(x, index):
        shape = (len(index),) + (1,) * (x.ndim - 2) + (index.shape[1],)
        return x.gather(-1, index.reshape(shape).expand(*x.shape[:-1], index.shape[1]))
    out['event_dist'] = columns(inputs['event_dist'], pe)
    out['spec_labels'] = columns(inputs['spec_labels'], pp)
    out['spec_transitions'] = columns(inputs['spec_transitions'].transpose(-1, -2), pe).transpose(-1, -2)
    if rule_too:
        p = inputs['spec_properties'].clone()
        for start, end, index in ((F._PROPS_OFFSET, F._TRIGGER_OFFSET, pp),
                                  (F._TRIGGER_OFFSET, F._RESPONSE_OFFSET, pe),
                                  (F._RESPONSE_OFFSET, F._K_OFFSET, pp)):
            p[..., start:end] = columns(p[..., start:end], index)
        out['spec_properties'] = p
    return out


def build_r1(corpus, original):
    """Append independently keyed FIT end traces; verify existing FIT draws exactly."""
    rows, counts = [], {}
    old_fit = jalon1.registry_rows(original['traces'], FIT, 'fit')
    reproduced = []
    for cell, (fsm_hash, spec_id) in sorted(E.cells(corpus).items()):
        if corpus.roots[fsm_hash].tuning_split != FIT:
            continue
        for name, end, n in (('fit', False, original['n_fit']), ('fit_end', True, 4)):
            drawn = {}
            for h in E.HORIZONS:
                table = E.WalkTable(corpus.specs[spec_id].spec, h)
                for k in E.KSTAR_MAIN:
                    drawn[h, k] = E._distinct(table, k, end, n, E._rng(original['seed'], cell, name, str(h), str(k)))
            tally = counts.setdefault(f'{FIT}/{name}', {'cells': 0, 'excluded': 0})
            if any(x is None for x in drawn.values()):
                tally['excluded'] += 1
                continue
            tally['cells'] += 1
            target = reproduced if name == 'fit' else rows
            for (h, k), walks in drawn.items():
                target.extend(dict(cell=cell, fsm_hash=fsm_hash, spec_id=spec_id, split=FIT,
                                   registry=name, horizon=h, k_star=k, events=list(ev)) for ev in walks)
    assert reproduced == old_fit, 'R1 changed existing FIT draws'
    out = {**original, 'n_fit_end': 4, 'counts': {**original['counts'], 'fit/fit_end': counts['fit/fit_end']},
           'traces': original['traces'] + rows}
    assert out['traces'][:len(original['traces'])] == original['traces']
    return out


def examples(corpus, rows, machines=None):
    """R1 FIT pairs; both end-of-trace pair kinds share the separate e_end tier."""
    rows = [r for r in rows if r['split'] == FIT and (machines is None or r['fsm_hash'] in machines)]
    end = jalon1.registry_rows(rows, FIT, 'fit_end')
    added = E.two_rule_pairs(corpus, end) + E.same_delay_pairs(corpus, end, random.Random(jalon1.SEED))
    from constrained_trace_ebm.pairs import prefixes
    # Filter before expanding prefixes: a two-machine ladder must not expand all FIT.
    parents = sorted(corpus.pairs_for_tuning_split(FIT), key=lambda p: p.pair_hash)
    base = [prefix for p in parents if p.tier in ('t1', 't2')
            and (machines is None or p.fsm_hash in machines) and jalon1._seen_rule(corpus, p)
            for prefix in prefixes(p)]
    main = jalon1.registry_rows(rows, FIT, 'fit')
    return (base + E.two_rule_pairs(corpus, main)
            + E.same_delay_pairs(corpus, main, random.Random(jalon1.SEED))
            + [replace(p, tier='e_end') for p in added])


def swapped_rows(corpus, rows, field):
    """Every retained trigger/response swap, with original k* and a synthetic spec ID."""
    if field not in ('trigger', 'response'):
        raise ValueError('field must be trigger or response')
    out, specs = [], {}
    for row in rows:
        spec = corpus.specs[row['spec_id']].spec
        prop, others = E.split_rule(spec)
        states = derive_states(spec.fsm, row['events'])
        for name in EVENTS if field == 'trigger' else ATOMIC_PROPS:
            if name == getattr(prop, field):
                continue
            changed = replace(prop, **{field: name})
            k, end = E.k_star(changed, spec.fsm, states, row['events'])
            if end or not 5 <= k <= 9 or k == row['k_star']:
                continue
            new_spec = replace(spec, properties=tuple(sorted((*others, changed), key=lambda p: p.id())))
            sid = planning_hash(new_spec)
            specs[sid] = new_spec
            out.append({**row, 'spec_id': sid, 'k_star': k, 'original_k_star': row['k_star'],
                        'original_spec_id': row['spec_id']})
    return out, specs


def link(original_tables, swapped_tables, thresholds, rows, grid=E.GRID_MAIN):
    """Seed tables aligned to retained swaps: joint and swapped-only machine bootstrap."""
    if not rows:
        raise ValueError('link needs at least one retained swap')
    if not (len(original_tables) == len(swapped_tables) == len(thresholds)):
        raise ValueError('link seed counts differ')
    joint, new = [], []
    for old, changed, theta in zip(original_tables, swapped_tables, thresholds):
        a = bascule.per_trace(old, theta, [r['original_k_star'] for r in rows], grid)['right']
        b = bascule.per_trace(changed, theta, [r['k_star'] for r in rows], grid)['right']
        joint.append(a & b)
        new.append(b)
    return {'J': bascule.combined(joint, rows), 'swapped': bascule.combined(new, rows),
            'delay_only_level': bascule.best_delay_only([r['k_star'] for r in rows], grid),
            'n_swaps': len(rows)}


def link_model(model, corpus, rows, arm, field):
    """One seed's link tables, with swapped specs and deadlines registered in the cache."""
    changed, specs = swapped_rows(corpus, rows, field)
    original = [{**r, 'spec_id': r['original_spec_id'], 'k_star': r['original_k_star']} for r in changed]
    # rule_at looks up corpus specs: a small corpus view supplies the synthetic rules.
    from types import SimpleNamespace
    view = SimpleNamespace(specs={**corpus.specs, **{sid: SimpleNamespace(spec=s) for sid, s in specs.items()}})
    extra = E.extra_specs(view, changed + original)
    cache = train.FeatureCache(corpus, extra)
    return (bascule.model_table(model, cache, view, original, E.GRID_MAIN, arm),
            bascule.model_table(model, cache, view, changed, E.GRID_MAIN, arm), changed)


def same_delay_scores(energy, rows, grid=E.GRID_MAIN):
    """Per-neighbour-pair scores and machine IDs for the threshold-free count contrast."""
    col = {k: j for j, k in enumerate(grid)}
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault((row['cell'], row['horizon']), {}).setdefault(row['k_star'], []).append(i)
    scores, paired_rows = [], []
    for by_k in groups.values():
        for k in sorted(by_k):
            if k not in col or k + 1 not in by_k:
                continue
            for a in by_k[k]:
                for b in by_k[k + 1]:
                    scores.append(energy[a, col[k]] < energy[b, col[k]])
                    paired_rows.append(rows[a])
    return np.asarray(scores, float), paired_rows


def count(tables, blind_tables, rows, grid=E.GRID_MAIN):
    """M3 minus its blind control, seeds averaged on identical neighbouring pairs."""
    if len(tables) != len(blind_tables) or not len(tables):
        raise ValueError('count needs matched nonempty seed tables')
    a = [same_delay_scores(t, rows, grid)[0] for t in tables]
    b = [same_delay_scores(t, rows, grid)[0] for t in blind_tables]
    paired_rows = same_delay_scores(tables[0], rows, grid)[1]
    if not paired_rows:
        raise ValueError('count needs neighbouring k* pairs')
    return bascule.paired(bascule.seed_mean(a), bascule.seed_mean(b), paired_rows)


def gate_r1(main, links, count_difference):
    """The three R1 clauses and the licensed sentence; thresholds are unchanged."""
    compare = bascule.gate(main)
    details = {field: bool(links[field]['J']['right']['low'] > 0 and
                          links[field]['swapped']['right']['low'] > links[field]['delay_only_level'])
               for field in ('trigger', 'response')}
    linked, counted = all(details.values()), count_difference['low'] > 0
    if not compare['passes']:
        sentence = 'H3: B'
    elif counted and linked:
        sentence = 'Le modèle lit la règle : il relie, compte et compare'
    elif counted:
        sentence = 'Le modèle lit le délai, pas qui déclenche ni qui répond'
    elif not linked:
        sentence = "Le modèle compare un délai, sans preuve qu’il compte"
    else:
        sentence = "Le modèle relie et compare, sans preuve qu’il compte mieux qu’un modèle sans règle"
    return {'compare': compare, 'link': {'passes': linked, **details},
            'count': {'passes': bool(counted), **count_difference},
            'passes': bool(compare['passes'] and linked and counted), 'sentence': sentence}


def verdict_agreement(original, renamed, theta):
    """Reported only: fraction of equal verdicts after an evaluation renaming."""
    return float(np.mean(bascule.verdicts(original, theta) == bascule.verdicts(renamed, theta)))


def renamed_table(model, cache, corpus, rows, arm, seed=0, grid=E.GRID_MAIN):
    """Fixed-seed renaming evaluation, with one permutation per trace across all deadlines."""
    generator = torch.Generator().manual_seed(seed)
    pe, pp = permutations(len(rows), generator)
    out = np.empty((len(rows), len(grid)))
    model.eval()
    with torch.no_grad():
        for (i, j), pair in bascule.registry_items(corpus, rows, grid):
            x = train._stack(cache, [pair], 'positive', arm)
            out[i, j] = model(**rename(x, (pe[i:i+1], pp[i:i+1]))).energy.item()
    return out


def tier_accuracy(model, cache, pairs, arm):
    """Ranking accuracy and exact pair counts per tier, without augmentation."""
    totals = {}
    model.eval()
    with torch.no_grad():
        for batch in train.batches(list(pairs), 64, None):
            pos, neg = train.energies(model, cache, batch, arm)
            for pair, right in zip(batch, (pos < neg).tolist()):
                n, correct = totals.get(pair.tier, (0, 0))
                totals[pair.tier] = n + 1, correct + int(right)
    return {tier: {'n': n, 'accuracy': good / n} for tier, (n, good) in sorted(totals.items())}


def _stream(training, rng, balanced):
    """Endless length-homogeneous batches. `balanced`: every step draws its kind of pair (tier) uniformly, so a
    kind that is 13 % of the pairs (same-delay) is not drowned by the corpus prefixes; else plain epochs."""
    groups = {}
    for pair in training:
        groups.setdefault(pair.tier if balanced else '', []).append(pair)
    queues = {tier: [] for tier in sorted(groups)}
    while True:
        tier = rng.choice(sorted(queues))
        if not queues[tier]:
            queues[tier] = train.batches(groups[tier], 64, rng)
        yield queues[tier].pop()


def fit_model(corpus, rows, arm, training, steps, *, seed=0, cache=None, checkpoint=None, log=None, balanced=False,
              held=None):
    """CPU float64 Adam, fixed FIT tier slice, final checkpoint (no dev selection)."""
    if arm not in train.M3_ARMS or steps < 1 or not training:
        raise ValueError('fit_model needs an M3 arm, positive steps and nonempty FIT pairs')
    if any(corpus.roots[p.fsm_hash].tuning_split != FIT for p in training):
        raise ValueError('fit_model accepts FIT machines only')
    torch.manual_seed(seed)
    model = train._build_model(arm).cpu().double()
    cache = cache or train.FeatureCache(corpus, E.extra_specs(corpus, [r for r in rows if r['split'] == FIT]))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng, generator = random.Random(seed), torch.Generator().manual_seed(seed)
    fixed = jalon1.dev_slice(list(training), size=320)
    step, curve = 0, []
    while step < steps:
        for batch in _stream(list(training), rng, balanced):
            model.train()
            sides = [train._stack(cache, batch, side, arm) for side in ('positive', 'negative')]
            if held is None:
                permutation = permutations(len(batch), generator)
            else:  # option A after jalon 1: these (trigger, response) couples are never visible
                from constrained_trace_ebm.jalon1_holdout import avoiding
                permutation = avoiding(sides, generator, held)
            pos, neg = [model(**rename(x, permutation)).energy for x in sides]
            loss = margin_loss(pos, neg, margin=0.5, alpha=1e-2)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite FIT loss')
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            step += 1
            if step == 1 or step % 50 == 0 or step == steps:
                point = {'step': step, 'loss': loss.item(), 'fit_tiers': tier_accuracy(model, cache, fixed, arm)}
                curve.append(point)
                if log:
                    log(point)
            if step == steps:
                break
    if checkpoint:
        Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'arm': arm, 'model_seed': seed, 'state_dict': model.state_dict(), 'best_step': step,
                    'best_dev_accuracy': None, 'selection': 'final_fit_only', 'steps': step,
                    'precision': 'float64', 'balanced': balanced, 'held': held, 'curve': curve}, checkpoint)
    return model, curve


def run(corpus_dir, option_e_path, arm, steps, out_dir, seed=0):
    """R1 training entry point: FIT only, final-step checkpoint and tier logs."""
    from constrained_trace_ebm.dataset import load_corpus
    corpus = load_corpus(corpus_dir)
    rows = [r for r in json.loads(Path(option_e_path).read_text())["traces"] if r["split"] == FIT]
    if not any(r["registry"] == "fit_end" for r in rows):
        raise ValueError("R1 training requires the fit_end registry")
    training = examples(corpus, rows)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"progress_{arm}_s{seed}.jsonl").open("w") as stream:
        def log(point):
            line = json.dumps(point)
            stream.write(line + "\n")
            stream.flush()
            print(line, flush=True)
        _, curve = fit_model(corpus, rows, arm, training, steps, seed=seed,
                             checkpoint=out_dir / f"{arm}_s{seed}.pt", log=log)
    report = {"arm": arm, "steps": steps, "seed": seed, "n_train": len(training), "curve": curve,
              "selection": "final_fit_only", "n_dev": 0}
    (out_dir / f"{arm}_s{seed}_{steps}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# ---------------------------------------------------------------------------
# R1-6, the assembly: three seeds per arm, then the three clauses (protocol R1, « Les mesures et la porte »).
# `jalon1.evaluate` writes each seed's threshold (frozen on fit) and its dev tables; `evaluate_links` adds the
# swapped-rule tables; `combine_r1` reads the files only, so a test can feed it energies written by hand.
# ---------------------------------------------------------------------------

CANDIDATES = ('m3s', 'm3l')  # smallest first: the smallest size that passes is kept
LINK_ARMS = CANDIDATES + ('m3s_eq', 'm3l_eq')  # the candidates and their ceiling (J is cited beside it)
FIELDS = ('trigger', 'response')


def link_path(out_dir, split, arm, seed):
    return Path(out_dir) / f'link_{split}_{arm}_s{seed}.npz'


def evaluate_links(corpus_dir, option_e_path, checkpoint, out_dir, split=DEV):
    """One seed's original- and swapped-rule tables on the main registry, for the trigger and the response."""
    from constrained_trace_ebm.dataset import TEST_STRUCTURAL, load_corpus
    payload = torch.load(checkpoint, weights_only=False, map_location='cpu')
    arm, seed = payload['arm'], payload['model_seed']
    if split == TEST_STRUCTURAL:  # R1-7: only a seed whose test_structural tables were read under the lock, once
        lock = Path(out_dir) / jalon1.TEST_LOCK
        state = json.loads(lock.read_text()) if lock.exists() else {}
        read = state.get('seeds', []) if state.get('arm') == arm else state.get('controls', {}).get(arm, [])
        if seed not in read or link_path(out_dir, split, arm, seed).exists():
            raise SystemExit(f'evaluate-links: {arm} seed {seed} not read under the test_structural lock, or already linked')
    elif split != DEV:
        raise SystemExit(f'evaluate-links: unknown split {split!r}')
    model = train._build_model(arm)
    model.load_state_dict(payload['state_dict'])
    corpus = load_corpus(corpus_dir)
    main = jalon1.registry_rows(json.loads(Path(option_e_path).read_text())['traces'], split, 'main')
    arrays = {}
    for field in FIELDS:
        original, swapped, kept = link_model(model, corpus, main, arm, field)
        arrays.update({f'{field}_original': original, f'{field}_swapped': swapped,
                       f'{field}_fsm_hash': np.array([r['fsm_hash'] for r in kept]),
                       f'{field}_k_star': np.array([r['k_star'] for r in kept]),
                       f'{field}_original_k_star': np.array([r['original_k_star'] for r in kept])})
    path = link_path(out_dir, split, arm, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def _seed_runs(out_dir, split, arm):
    """{seed: (theta, main table)} from the files `jalon1.evaluate` wrote."""
    runs = {}
    for path in sorted(Path(out_dir).glob(f'eval_{split}_{arm}_s*.json')):
        run = json.loads(path.read_text())
        if run['arm'] == arm:  # the glob of m3s also matches m3s_eq
            runs[run['seed']] = (run['theta'], np.load(path.with_suffix('.npz'))['main'])
    return runs


def _link_from_files(out_dir, split, arm, runs, field):
    """`link` over the seeds; every seed must hold the same retained swaps, in the same order."""
    originals, swapped, thetas, rows = [], [], [], None
    for seed, (theta, _) in sorted(runs.items()):
        data = np.load(link_path(out_dir, split, arm, seed))
        mine = [{'fsm_hash': str(m), 'k_star': int(k), 'original_k_star': int(o)} for m, k, o in
                zip(data[f'{field}_fsm_hash'], data[f'{field}_k_star'], data[f'{field}_original_k_star'])]
        if rows is not None and mine != rows:
            raise ValueError(f'combine_r1: {arm} seed {seed} holds other {field} swaps than seed 0')
        rows = mine
        originals.append(data[f'{field}_original'])
        swapped.append(data[f'{field}_swapped'])
        thetas.append(theta)
    return link(originals, swapped, thetas, rows)


def combine_r1(option_e_path, out_dir, split=DEV):
    """The three clauses for each candidate and for the ceiling, and the smallest candidate that passes."""
    main = jalon1.registry_rows(json.loads(Path(option_e_path).read_text())['traces'], split, 'main')
    k_stars = [r['k_star'] for r in main]
    out = {'split': split, 'arms': {}}
    for arm in LINK_ARMS:
        runs = _seed_runs(out_dir, split, arm)
        if not runs:
            continue
        blind = _seed_runs(out_dir, split, arm[:3] + '_blind')
        if sorted(blind) != sorted(runs):
            raise ValueError(f'combine_r1: {arm} seeds {sorted(runs)} but its blind control has {sorted(blind)}')
        seeds = sorted(runs)
        if any(runs[s][1].shape != (len(main), len(E.GRID_MAIN)) for s in seeds):
            raise ValueError(f'combine_r1: {arm} main tables do not match the registry of {option_e_path}')
        rights = [bascule.per_trace(runs[s][1], runs[s][0], k_stars, E.GRID_MAIN)['right'] for s in seeds]
        compare = bascule.combined(rights, main)
        links = {field: _link_from_files(out_dir, split, arm, runs, field) for field in FIELDS}
        difference = count([runs[s][1] for s in seeds], [blind[s][1] for s in seeds], main)
        out['arms'][arm] = {'seeds': seeds, 'compare': compare, 'link': links, 'count_minus_blind': difference,
                            'gate': gate_r1(compare, links, difference)}
    passing = [a for a in CANDIDATES if a in out['arms'] and out['arms'][a]['gate']['passes']]
    out['kept'] = passing[0] if passing else None
    Path(out_dir, f'combined_r1_{split}.json').write_text(json.dumps(out, indent=1))
    return out

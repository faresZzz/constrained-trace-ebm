"""FIT-only M3 ladder: python scripts/fit_ladder_m3.py <arm> <n_machines> <steps> [balanced]."""

import json
import random
import sys
from pathlib import Path

import torch

from constrained_trace_ebm import jalon1_r1 as R, option_e, train
from constrained_trace_ebm.dataset import FIT, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def main(arm, n_machines, steps, balanced=False):
    if arm not in train.M3_ARMS or n_machines < 1 or steps < 1:
        raise SystemExit('expected an M3 arm, positive machine count and positive steps')
    torch.set_num_threads(1)
    corpus = load_corpus(ROOT / 'data/corpus_j1')
    rows = [r for r in json.loads((ROOT / 'data/corpus_j1/option_e_r1.json').read_text())['traces']
            if r['split'] == FIT]
    machines = sorted(r.fsm_hash for r in corpus.roots_for_tuning_split(FIT))
    if 2 * n_machines > len(machines):
        raise SystemExit('not enough FIT machines for the two disjoint machine groups')
    first, following = set(machines[:n_machines]), set(machines[n_machines:2*n_machines])
    # Build only pairs from the selected FIT machines, including corpus tiers t1/t2.
    selected_rows = [r for r in rows if r['fsm_hash'] in first | following]
    pairs = [p for p in R.examples(corpus, selected_rows, machines=first | following) if p.fsm_hash in first | following]
    training, heldout = [], []
    rng = random.Random(0)
    for tier in sorted({p.tier for p in pairs}):
        group = sorted((p for p in pairs if p.tier == tier and p.fsm_hash in first),
                       key=lambda p: (p.parent_pair_hash, p.length))
        # Keep all prefixes / duplicate occurrences of a pair on the same side.
        keys = sorted({p.parent_pair_hash for p in group})
        rng.shuffle(keys)
        keep = set(keys[:int(0.8 * len(keys))])
        training.extend(p for p in group if p.parent_pair_hash in keep)
        heldout.extend(p for p in group if p.parent_pair_hash not in keep)
    next_pairs = [p for p in pairs if p.fsm_hash in following]
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, selected_rows))
    out = ROOT / 'results/jalon1/r1_fit_ladder'
    out.mkdir(parents=True, exist_ok=True)
    stem = out / (f'{arm}_n{n_machines}_steps{steps}' + ('_balanced' if balanced else ''))
    model, curve = R.fit_model(corpus, selected_rows, arm, training, steps, cache=cache,
                               checkpoint=stem.with_suffix('.pt'), balanced=balanced,
                               log=lambda p: print(json.dumps(p), flush=True))
    report = {'arm': arm, 'n_machines': n_machines, 'steps': steps, 'seed': 0, 'balanced': balanced,
              'fit_machines': sorted(first), 'next_fit_machines': sorted(following),
              'split_unit': 'parent_pair_hash, stratified by tier; floor(80% unique parents)',
              'training': R.tier_accuracy(model, cache, training, arm),
              'heldout_same_machines': R.tier_accuracy(model, cache, heldout, arm),
              'next_fit_machines_scores': R.tier_accuracy(model, cache, next_pairs, arm), 'curve': curve}
    stem.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), len(sys.argv) > 4 and sys.argv[4] == 'balanced')

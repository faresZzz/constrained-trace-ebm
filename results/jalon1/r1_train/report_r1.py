"""R1 dev breakdowns (reported, not gated): right switch by k* and horizon, same-delay scores, renaming agreement."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from constrained_trace_ebm import bascule as B, jalon1, jalon1_r1 as R, option_e as E, train
from constrained_trace_ebm.dataset import load_corpus

ROOT = Path(__file__).resolve().parents[3]
EV = Path(__file__).parent / 'eval_dev'
rows = jalon1.registry_rows(json.loads((ROOT / 'data/corpus_j1/option_e_r1.json').read_text())['traces'], 'dev', 'main')
ks = [r['k_star'] for r in rows]
out = {}
for arm in ('m3s', 'm3l', 'm3s_eq', 'm3l_eq', 'm3s_blind', 'm3l_blind', 'm3s_khid', 'm3l_khid'):
    runs = R._seed_runs(EV, 'dev', arm)
    rights = np.mean([B.per_trace(t, th, ks, E.GRID_MAIN)['right'] for th, t in runs.values()], axis=0)
    out[arm] = {'by_k_star': {k: float(rights[[x == k for x in ks]].mean()) for k in sorted(set(ks))},
                'by_horizon': {h: float(rights[[r['horizon'] == h for r in rows]].mean())
                               for h in sorted({r['horizon'] for r in rows})},
                'same_delay': [float(R.same_delay_scores(t, rows)[0].mean()) for _, t in runs.values()]}
if '--rename' in sys.argv:
    corpus = load_corpus(ROOT / 'data/corpus_j1')
    cache = train.FeatureCache(corpus, E.extra_specs(corpus, rows))
    for arm in ('m3s', 'm3l'):
        runs, agree = R._seed_runs(EV, 'dev', arm), []
        for seed, (theta, table) in sorted(runs.items()):
            payload = torch.load(ROOT / f'results/jalon1/r1_train/{arm}_s{seed}.pt', weights_only=False)
            model = train._build_model(arm)
            model.load_state_dict(payload['state_dict'])
            renamed = R.renamed_table(model, cache, corpus, rows, arm, seed=seed)
            agree.append({'agreement': R.verdict_agreement(table, renamed, theta),
                          'right_renamed': float(B.per_trace(renamed, theta, ks, E.GRID_MAIN)['right'].mean())})
        out[arm]['renaming'] = agree
(EV / 'report_r1_dev.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

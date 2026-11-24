"""Step 2 check, both ways: the seal path (`repair_pool` + freeze) rebuilds step 1's frozen dev registry.

Real: dev conventions -> fingerprint 3d98ee... and pairs 1 173 / 777 (journal, 24/11 freeze).
Mutant (`--mutant`): the fit convention (no deadline 7) -> a different fingerprint. No model is read.
Run: .venv/bin/python results/jalon2/step2_impl/check_dev.py [--mutant]
"""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location('step2', Path('scripts/jalon2_step2.py'))
STEP2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(STEP2)
STEP = STEP2.STEP
EXPECTED = '3d98eea588bef37439818d78707e749919d94fdee96e161afddc3db07a7fa7b4'

mutant = '--mutant' in sys.argv
specs, rows = STEP.GuardedCorpus(Path('data/corpus_j1')).for_split('dev')
sources, rules, _ = STEP.kept_sources(specs, rows, 'fit' if mutant else 'dev')
machines = sorted({r['fsm_hash'] for r in rows})
pool, missing = STEP2.repair_pool(machines, sources, rules)
registry = STEP.freeze(pool, c=20)
pairs, counts = STEP.pair_registry(registry, rules)
fp = STEP.fingerprint(registry)
out = dict(mutant=mutant, traces=len(registry), fingerprint=fp, equal=fp == EXPECTED, missing=missing,
           pairs={f: (v['pairs'], v['machines_covered']) for f, v in counts.items()})
print(json.dumps(out))
Path(f'results/jalon2/step2_impl/check_dev{"_mutant" if mutant else ""}.json').write_text(json.dumps(out, indent=2) + '\n')

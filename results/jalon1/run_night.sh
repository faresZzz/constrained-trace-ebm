#!/bin/zsh
# Jalon 1, night of 16/11 (approved by Captain 20:31 UTC): base corpus with 1.a, option E, then pilot.
set -e
cd ~/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
echo "build start $(date)"
python -c "
import time; from pathlib import Path
from constrained_trace_ebm import build
t=time.time(); build.build(20260808, Path('data/corpus_j1'), n_candidate_roots=4000); print('build seconds', round(time.time()-t))
"
echo "option E start $(date)"
python -m constrained_trace_ebm.jalon1 build-e data/corpus_j1 data/corpus_j1/option_e.json
echo "corpus done $(date)"

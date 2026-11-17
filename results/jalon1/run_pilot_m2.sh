#!/bin/zsh
# Pilot of M2 again after the output-norm fix (journal, 17/11): 1000 steps, seed 0, both variants.
set -e
cd ~/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
for arm in m2_number m2_marks; do
  echo "pilot $arm start $(date)"
  python -m constrained_trace_ebm.jalon1 train data/corpus_j1 data/corpus_j1/option_e.json $arm 1000 results/jalon1/pilot > results/jalon1/pilot_$arm.log 2>&1
  echo "pilot $arm done $(date)"
done
echo "pilot all done $(date)"

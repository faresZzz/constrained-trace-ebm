#!/bin/zsh
# Jalon 1 pilot (protocol step 6): levels on the built registries, then 1000 steps, seed 0, for M1, M2-nombre, M2-marques.
set -e
cd ~/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
python -m constrained_trace_ebm.jalon1 levels data/corpus_j1/option_e.json results/jalon1/levels.json > /dev/null
echo "levels done $(date)"
for arm in global m2_number m2_marks; do
  echo "pilot $arm start $(date)"
  python -m constrained_trace_ebm.jalon1 train data/corpus_j1 data/corpus_j1/option_e.json $arm 1000 results/jalon1/pilot > results/jalon1/pilot_$arm.log 2>&1
  echo "pilot $arm done $(date)"
done
echo "pilot all done $(date)"

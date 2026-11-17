#!/bin/zsh
# Jalon 1, step 7 on the Mac: 2 000 steps, 3 seeds, grid point 0, then the dev evaluation of each run.
# Launch: nohup caffeinate -is zsh results/jalon1/run_full.sh > results/jalon1/full.log 2>&1 &
# Resumable: a run whose checkpoint exists is not retrained; an evaluation already written is not redone.
# Sequential on purpose: one M2 at a time (about 10 GB each on this 16 GB Mac).
set -e
cd ~/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
OUT=results/jalon1/full
STEPS=2000
mkdir -p $OUT
for arm in global c0 c1p c2 m2_number m2_marks; do
  for seed in 0 1 2; do
    ckpt=$OUT/${arm}_g0_s${seed}.pt
    if [[ ! -f $ckpt ]]; then
      echo "train $arm s$seed start $(date)"
      python -m constrained_trace_ebm.jalon1 train data/corpus_j1 data/corpus_j1/option_e.json $arm $STEPS $OUT $seed > $OUT/train_${arm}_s${seed}.log 2>&1
      echo "train $arm s$seed done $(date)"
    fi
    if [[ ! -f $OUT/eval_dev_${arm}_s${seed}.json ]]; then
      echo "eval $arm s$seed start $(date)"
      python -m constrained_trace_ebm.jalon1 evaluate data/corpus_j1 data/corpus_j1/option_e.json $ckpt $OUT > $OUT/eval_${arm}_s${seed}.log 2>&1
      echo "eval $arm s$seed done $(date)"
    fi
  done
done
python -m constrained_trace_ebm.jalon1 combine data/corpus_j1/option_e.json $OUT > $OUT/combine.log 2>&1
echo "all done $(date)"

#!/bin/zsh
# R1-6: dev evaluation of the 24 checkpoints (threshold frozen on fit), swapped-rule tables for the
# candidates and the ceiling, then the three clauses. Run only once every checkpoint exists.
cd /Users/captain/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
OUT=results/jalon1/r1_train
EV=$OUT/eval_dev
mkdir -p $EV
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ls $OUT/m3*_s?.pt | xargs -P 6 -L 1 zsh -c '
  arm=$(basename $0 .pt)
  echo "$(date +%H:%M:%S) eval $arm" >> '"$EV"'/queue.log
  [ -f '"$EV"'/eval_dev_$arm.json ] || python -m constrained_trace_ebm.jalon1 evaluate data/corpus_j1 data/corpus_j1/option_e_r1.json $0 '"$EV"' > '"$EV"'/eval_$arm.log 2>&1
  case $arm in m3s_s*|m3l_s*|m3s_eq_s*|m3l_eq_s*)
    [ -f '"$EV"'/link_dev_$arm.npz ] || python -m constrained_trace_ebm.jalon1 evaluate-links data/corpus_j1 data/corpus_j1/option_e_r1.json $0 '"$EV"' >> '"$EV"'/eval_$arm.log 2>&1;;
  esac
  echo "$(date +%H:%M:%S) done $arm rc=$?" >> '"$EV"'/queue.log'
python -m constrained_trace_ebm.jalon1 combine data/corpus_j1/option_e_r1.json $EV > $EV/combine.log 2>&1
python -m constrained_trace_ebm.jalon1 combine-r1 data/corpus_j1/option_e_r1.json $EV > $EV/combine_r1.log 2>&1
echo "$(date +%H:%M:%S) ALL DONE" >> $EV/queue.log

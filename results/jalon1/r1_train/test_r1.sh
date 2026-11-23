#!/bin/zsh
# R1-7: test_structural read once for M3-S, then its rule-blind control and ceiling (journal 23/11 night).
# Sequential: the read_once lock is a single file. Run once; the lock refuses any second read.
cd /Users/captain/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
OUT=results/jalon1/r1_train
EV=$OUT/eval_test
mkdir -p $EV
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
D=(data/corpus_j1 data/corpus_j1/option_e_r1.json)
for seed in 0 1 2; do
  for arm in m3s m3s_blind m3s_eq; do
    echo "$(date +%H:%M:%S) evaluate $arm s$seed" >> $EV/queue.log
    python -m constrained_trace_ebm.jalon1 evaluate $D $OUT/${arm}_s$seed.pt $EV test_structural >> $EV/eval_${arm}_s$seed.log 2>&1 \
      || { echo "FAILED evaluate $arm s$seed" >> $EV/queue.log; exit 1; }
    if [ $arm != m3s_blind ]; then
      python -m constrained_trace_ebm.jalon1 evaluate-links $D $OUT/${arm}_s$seed.pt $EV test_structural >> $EV/eval_${arm}_s$seed.log 2>&1 \
        || { echo "FAILED links $arm s$seed" >> $EV/queue.log; exit 1; }
    fi
  done
done
python -m constrained_trace_ebm.jalon1 combine data/corpus_j1/option_e_r1.json $EV test_structural > $EV/combine.log 2>&1
python -m constrained_trace_ebm.jalon1 combine-r1 data/corpus_j1/option_e_r1.json $EV test_structural > $EV/combine_r1.log 2>&1
echo "$(date +%H:%M:%S) ALL DONE" >> $EV/queue.log

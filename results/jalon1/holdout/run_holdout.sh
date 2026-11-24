#!/bin/zsh
# Option A after jalon 1 (journal 24/11): M3-S with six (trigger, response) couples never visible, 3 seeds,
# 20 000 steps, FIT only; then the held / seen reading on dev for these runs and for the R1 M3-S (reference).
# Launch: nohup caffeinate -i zsh results/jalon1/holdout/run_holdout.sh > results/jalon1/holdout/nohup.log 2>&1 &
cd /Users/captain/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
OUT=results/jalon1/holdout
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 0 1 2; do echo $seed; done | xargs -P 3 -L 1 zsh -c '
  [ -f '"$OUT"'/m3s_held_s$0_20000.json ] && exit 0
  echo "$(date +%H:%M:%S) start held s$0" >> '"$OUT"'/queue.log
  python -m constrained_trace_ebm.jalon1_holdout train data/corpus_j1 data/corpus_j1/option_e_r1.json 20000 '"$OUT"' $0 > '"$OUT"'/held_s$0.log 2>&1
  echo "$(date +%H:%M:%S) end held s$0 rc=$?" >> '"$OUT"'/queue.log'
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
R1=results/jalon1/r1_train
python -m constrained_trace_ebm.jalon1_holdout evaluate data/corpus_j1 data/corpus_j1/option_e_r1.json $OUT/holdout_dev_held.json \
  $OUT/m3s_held_s0.pt $OUT/m3s_held_s1.pt $OUT/m3s_held_s2.pt > $OUT/eval_held.log 2>&1 &
python -m constrained_trace_ebm.jalon1_holdout evaluate data/corpus_j1 data/corpus_j1/option_e_r1.json $OUT/holdout_dev_reference.json \
  $R1/m3s_s0.pt $R1/m3s_s1.pt $R1/m3s_s2.pt > $OUT/eval_reference.log 2>&1 &
wait
echo "$(date +%H:%M:%S) ALL DONE" >> $OUT/queue.log

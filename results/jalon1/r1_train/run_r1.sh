#!/bin/zsh
# R1-5: 8 M3 arms x 3 seeds, 20 000 steps, FIT only, final checkpoint. One thread per job, 7 jobs at once.
cd /Users/captain/Documents/Projects/constrained-trace-ebm
source .venv/bin/activate
OUT=results/jalon1/r1_train
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for arm in m3l m3l_blind m3l_khid m3l_eq m3s m3s_blind m3s_khid m3s_eq; do
  for seed in 0 1 2; do echo "$arm $seed"; done
done | xargs -P 7 -L 1 zsh -c '
  [ -f '"$OUT"'/$0_s$1_20000.json ] && exit 0
  echo "$(date +%H:%M:%S) start $0 s$1" >> '"$OUT"'/queue.log
  python -m constrained_trace_ebm.jalon1 train data/corpus_j1 data/corpus_j1/option_e_r1.json $0 20000 '"$OUT"' $1 > '"$OUT"'/$0_s$1.log 2>&1
  echo "$(date +%H:%M:%S) end $0 s$1 rc=$?" >> '"$OUT"'/queue.log'
echo "$(date +%H:%M:%S) ALL DONE" >> $OUT/queue.log

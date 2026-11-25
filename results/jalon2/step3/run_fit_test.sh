#!/bin/zsh
# Milestone 2, step 3: fit test (FIT machines only, seed 0). Launched detached: nohup caffeinate -i zsh run_fit_test.sh
# Settings of this first pass: share 0.5, A2 3 phases, soft weight 1. Jalon 1 ladder precedent: 2 machines x 2000
# steps, 32 machines x 6000 steps.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py
for N STEPS ROWS SOFT in 2 2000 32 512 32 6000 128 4096; do
  OUT=results/jalon2/step3/fit_n$N; mkdir -p $OUT
  echo "n=$N start $(date -u +%H:%M:%S)"
  for ARM in a1 blind_a1 a3 blind_a3; do
    $P $S fit-test --seed 0 --arm $ARM --machines $N --steps $STEPS --soft-n $SOFT --out $OUT > $OUT/log_$ARM.txt 2>&1 &
  done
  wait
  for ARM in a2 blind_a2; do
    $P $S fit-test --seed 0 --arm $ARM --machines $N --steps $STEPS --phases 3 --a2-rows $ROWS --init $OUT \
      --out $OUT > $OUT/log_$ARM.txt 2>&1 &
  done
  wait
  echo "n=$N done $(date -u +%H:%M:%S)"
done
echo ALL_DONE

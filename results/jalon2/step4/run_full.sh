#!/bin/zsh
# Step 4 full runs (journal 25/11): 101 FIT machines, 20 000 steps, seeds 0-2. No dev.
# A3 from M3-S; per seed a chain A1 -> (A2, A2-ladder) from that seed's A1 checkpoint.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py; OUT=results/jalon2/step4/full
mkdir -p $OUT; echo "start $(date -u +%H:%M:%S)"
g() { $P $S fit-test --machines 101 --steps 20000 --share 0.5 --out $OUT "$@" ; }
for SEED in 0 1 2; do
  g --seed $SEED --arm a3 --soft-n 12928 --soft-weight 0.3 > $OUT/log_a3_s$SEED.txt 2>&1 &
  (
    g --seed $SEED --arm a1 --margin-new 0.5 > $OUT/log_a1_s$SEED.txt 2>&1 && echo "a1 s$SEED done $(date -u +%H:%M:%S)"
    g --seed $SEED --arm a2 --phases 3 --a2-rows 808 --margin-new 0.1 --init $OUT > $OUT/log_a2_s$SEED.txt 2>&1 &
    g --seed $SEED --arm a2l --phases 3 --a2-rows 808 --margin-new 0.5 --init $OUT > $OUT/log_a2l_s$SEED.txt 2>&1 &
    wait
  ) &
done
wait; ls $OUT/*.pt; echo "ALL_DONE $(date -u +%H:%M:%S)"

#!/bin/zsh
# Fit test, second pass (25/11). A2: new-pair batches balanced a1/a2 and more rows per collection (pass 1: a2 pairs
# reached only 49-54 % ranking accuracy, 1.8 % of the new pairs). A3: soft weight 0.3 (pass 1 at 1.0: soft R2 0.85
# on 32 machines but milestone 1 pair accuracy fell to 0.906 on 2 machines). A2 starts from the pass-1 A1 checkpoints.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py
for N STEPS ROWS SOFT in 2 2000 64 512 32 6000 256 4096; do
  IN=results/jalon2/step3/fit_n$N; OUT=results/jalon2/step3/fit2_n$N; mkdir -p $OUT
  echo "n=$N start $(date -u +%H:%M:%S)"
  for ARM in a2 blind_a2; do
    $P $S fit-test --seed 0 --arm $ARM --machines $N --steps $STEPS --phases 3 --a2-rows $ROWS --balance-new \
      --init $IN --out $OUT > $OUT/log_$ARM.txt 2>&1 &
  done
  for ARM in a3 blind_a3; do
    $P $S fit-test --seed 0 --arm $ARM --machines $N --steps $STEPS --soft-n $SOFT --soft-weight 0.3 \
      --out $OUT > $OUT/log_$ARM.txt 2>&1 &
  done
  wait
  echo "n=$N done $(date -u +%H:%M:%S)"
done
echo ALL_DONE

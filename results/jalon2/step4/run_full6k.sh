#!/bin/zsh
# Step 4, 6 000-step runs (journal 26/11), then solver D on the 200 FIT rows. No dev.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py; OUT=results/jalon2/step4/full6k; R=results/jalon2/step4/fit_read6k
mkdir -p $OUT $R; echo "start $(date -u +%H:%M:%S)"
g() { $P $S fit-test --machines 101 --steps 6000 --share 0.5 --out $OUT "$@" ; }
for SEED in 0 1 2; do
  g --seed $SEED --arm a3 --soft-n 12928 --soft-weight 0.3 > $OUT/log_a3_s$SEED.txt 2>&1 &
  (
    g --seed $SEED --arm a1 --margin-new 0.5 > $OUT/log_a1_s$SEED.txt 2>&1 && echo "a1 s$SEED done $(date -u +%H:%M:%S)"
    g --seed $SEED --arm a2 --phases 3 --a2-rows 808 --margin-new 0.1 --init $OUT > $OUT/log_a2_s$SEED.txt 2>&1 &
    g --seed $SEED --arm a2l --phases 3 --a2-rows 808 --margin-new 0.5 --init $OUT > $OUT/log_a2l_s$SEED.txt 2>&1 &
    wait
  ) &
done
wait; echo "train done $(date -u +%H:%M:%S)"
ls $OUT/*.pt | xargs -P 8 -I{} zsh -c 'n=$(basename {} .pt); '"$P $S"' fit-descend --machines 101 --rows 200 --checkpoint {} --out '"$R"'/${n}_d.json > '"$R"'/log_$n.txt 2>&1'
ls $R/*.json | wc -l; echo "ALL_DONE $(date -u +%H:%M:%S)"

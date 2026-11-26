#!/bin/zsh
# Step 4 fit read (journal 25/11): solver D and B on 200 FIT registry rows (101 machines), 8 at a time. No dev.
cd "$(dirname "$0")/../../.."
until grep -q ALL_DONE results/jalon2/step4/run_full.log; do sleep 60; done
P=.venv/bin/python; S=scripts/jalon2_step3.py; F=results/jalon2/step4/full; OUT=results/jalon2/step4/fit_read
mkdir -p $OUT; echo "start $(date -u +%H:%M:%S)"
jobs=()
for SEED in 0 1 2; do
  for NAME CK in a0 results/jalon1/r1_train/m3s_s$SEED.pt a1 $F/a1_s$SEED.pt a2 $F/a2_s$SEED.pt a2l $F/a2l_s$SEED.pt a3 $F/a3_s$SEED.pt; do
    jobs+=("$CK ${NAME}_s${SEED}_d d 6")
    jobs+=("$CK ${NAME}_s${SEED}_b6 b 6")
    [[ $NAME != a3 ]] && for B in 1 2 4; do jobs+=("$CK ${NAME}_s${SEED}_b$B b $B"); done
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 8 -L 1 zsh -c "$P $S fit-descend --machines 101 --rows 200 --checkpoint \$0 --solver \$2 --beta \$3 --out $OUT/\$1.json > $OUT/log_\$1.txt 2>&1"
ls $OUT/*.json | wc -l; echo "ALL_DONE $(date -u +%H:%M:%S)"

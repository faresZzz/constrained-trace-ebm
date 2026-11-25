#!/bin/zsh
# A2-ladder grid (D20, journal 25/11), then solver D on held-out FIT machines (33-64 in hash order). No dev.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py; IN=results/jalon2/step3/fit_n32; OUT=results/jalon2/step3/grid_a2l
mkdir -p $OUT; echo "train start $(date -u +%H:%M:%S)"
g() { $P $S fit-test --seed 0 --arm a2l --machines 32 --steps 6000 --phases 3 --a2-rows 256 --share 0.5 --init $IN --out $OUT "$@" ; }
g --tag _L1 --margin-new 0.1 > $OUT/log_L1.txt 2>&1 &
g --tag _L2 --margin-new 0.5 > $OUT/log_L2.txt 2>&1 &
wait; echo "eval start $(date -u +%H:%M:%S)"
for NAME in L1 L2; do
  $P $S fit-descend --skip 32 --checkpoint $OUT/a2l_${NAME}_s0.pt --out $OUT/held_$NAME.json > $OUT/log_held_$NAME.txt 2>&1 &
done
wait; echo ALL_DONE

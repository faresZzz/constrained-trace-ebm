#!/bin/zsh
# Step 4 timed pilot (journal 25/11): seed 0, 101 FIT machines, 2 000 steps, four arm kinds at once. No dev.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py; OUT=results/jalon2/step4/pilot; IN=results/jalon2/step3/fit_n32
mkdir -p $OUT; echo "start $(date -u +%H:%M:%S)"
g() { $P $S fit-test --seed 0 --machines 101 --steps 2000 --share 0.5 --out $OUT "$@" ; }
g --arm a1 --margin-new 0.5 > $OUT/log_a1.txt 2>&1 &
g --arm a2 --phases 3 --a2-rows 808 --margin-new 0.1 --init $IN > $OUT/log_a2.txt 2>&1 &
g --arm a2l --phases 3 --a2-rows 808 --margin-new 0.5 --init $IN > $OUT/log_a2l.txt 2>&1 &
g --arm a3 --soft-n 12928 --soft-weight 0.3 > $OUT/log_a3.txt 2>&1 &
wait; echo "ALL_DONE $(date -u +%H:%M:%S)"

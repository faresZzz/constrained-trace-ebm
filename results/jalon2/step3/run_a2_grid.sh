#!/bin/zsh
# A2 grid (journal, 25/11), then solver D on held-out FIT machines (33-64 in hash order). No dev.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py; IN=results/jalon2/step3/fit_n32; OUT=results/jalon2/step3/grid_a2
mkdir -p $OUT; echo "train start $(date -u +%H:%M:%S)"
g() { $P $S fit-test --seed 0 --arm a2 --machines 32 --steps 6000 --phases 3 --a2-rows 256 --init $IN --out $OUT "$@" ; }
g --tag _G1 --share 0.5 --margin-new 0.1 > $OUT/log_G1.txt 2>&1 &
g --tag _G2 --share 0.5 --margin-new 0.1 --balance-new > $OUT/log_G2.txt 2>&1 &
g --tag _G3 --share 0.2 --margin-new 0.5 --balance-new > $OUT/log_G3.txt 2>&1 &
g --tag _G4 --share 0.2 --margin-new 0.1 --balance-new > $OUT/log_G4.txt 2>&1 &
wait; echo "eval start $(date -u +%H:%M:%S)"
typeset -A CK
CK=(A0 results/jalon1/r1_train/m3s_s0.pt A1 $IN/a1_s0.pt A2p1 $IN/a2_s0.pt A2p2 results/jalon2/step3/fit2_n32/a2_s0.pt
    G1 $OUT/a2_G1_s0.pt G2 $OUT/a2_G2_s0.pt G3 $OUT/a2_G3_s0.pt G4 $OUT/a2_G4_s0.pt)
i=0
for NAME in ${(k)CK}; do
  $P $S fit-descend --skip 32 --checkpoint ${CK[$NAME]} --out $OUT/held_$NAME.json > $OUT/log_held_$NAME.txt 2>&1 &
  i=$((i+1)); if (( i % 4 == 0 )); then wait; fi
done
wait; echo ALL_DONE

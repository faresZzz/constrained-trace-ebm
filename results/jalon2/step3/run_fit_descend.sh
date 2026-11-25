#!/bin/zsh
# Fit-side diagnostic (25/11): solver D with each checkpoint on the same 400 FIT registry rows of the 32 fit-test
# machines. Does training an arm help or hurt descent on fit? No dev.
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step3.py; O=results/jalon2/step3/descend; mkdir -p $O
typeset -A CK
CK=(A0 results/jalon1/r1_train/m3s_s0.pt A1 results/jalon2/step3/fit_n32/a1_s0.pt
    A2p1 results/jalon2/step3/fit_n32/a2_s0.pt A2p2 results/jalon2/step3/fit2_n32/a2_s0.pt
    A3p1 results/jalon2/step3/fit_n32/a3_s0.pt A3p2 results/jalon2/step3/fit2_n32/a3_s0.pt
    B0 results/jalon1/r1_train/m3s_blind_s0.pt B1 results/jalon2/step3/fit_n32/blind_a1_s0.pt
    B2p2 results/jalon2/step3/fit2_n32/blind_a2_s0.pt B3p2 results/jalon2/step3/fit2_n32/blind_a3_s0.pt)
i=0
for NAME in ${(k)CK}; do
  $P $S fit-descend --checkpoint ${CK[$NAME]} --out $O/$NAME.json > $O/log_$NAME.txt 2>&1 &
  i=$((i+1)); if (( i % 5 == 0 )); then wait; fi
done
wait
echo ALL_DONE

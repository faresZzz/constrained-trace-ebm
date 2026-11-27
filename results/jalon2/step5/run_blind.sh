#!/bin/zsh
# D19 with A0 retained: the rule-blind control is milestone 1's m3s_blind_s{0,1,2} as they are (A0 trains nothing).
cd "$(dirname "$0")/../../.."
P=.venv/bin/python; S=scripts/jalon2_step5.py; OUT=results/jalon2/step5/dev; PARTS=4
echo "start $(date -u +%H:%M:%S)"
for s in 0 1 2; do for p in $(seq 0 $((PARTS-1))); do echo "blind_s$s $p results/jalon1/r1_train/m3s_blind_s$s.pt"; done; done |
  xargs -P 8 -L 1 zsh -c "$P $S read --checkpoint \$2 --name \$0 --out $OUT --part \$1 --parts $PARTS > $OUT/logs/\$0_p\$1.txt 2>&1; echo \"\$0 \$1 exit \$? \$(date -u +%H:%M:%S)\""
echo "ALL_DONE $(date -u +%H:%M:%S)"

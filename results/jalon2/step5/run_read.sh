#!/bin/zsh
# Step 5 read (journal 26/11). Usage: run_read.sh dev | run_read.sh smoke   (smoke: 3 FIT machines, never dev)
# 15 checkpoints x PARTS shards + the controls, 8 at a time, then the analysis.
cd "$(dirname "$0")/../../.."
MODE=$1; P=.venv/bin/python; S=scripts/jalon2_step5.py; PARTS=4
if [[ $MODE == dev ]]; then OUT=results/jalon2/step5/dev; EXTRA=""; AN=""
elif [[ $MODE == smoke ]]; then OUT=results/jalon2/step5/smoke; EXTRA="--fit-machines 3"; AN="--smoke"
else echo "usage: $0 dev|smoke"; exit 1; fi
mkdir -p $OUT/logs
ck() { case $1 in a0) echo results/jalon1/r1_train/m3s_s$2.pt;; a1) echo results/jalon2/step4/full/a1_s$2.pt;;
       *) echo results/jalon2/step4/full6k/$1_s$2.pt;; esac }
echo "start $(date -u +%H:%M:%S)"
{
  for p in $(seq 0 $((PARTS-1))); do echo "controls x $p"; done
  for a in a0 a1 a2 a2l a3; do for s in 0 1 2; do for p in $(seq 0 $((PARTS-1))); do
    echo "read ${a}_s$s $p $(ck $a $s)"; done; done; done
} | xargs -P 8 -L 1 zsh -c '
  if [[ $0 == controls ]]; then '"$P $S"' controls --out '"$OUT"' --part $2 --parts '"$PARTS $EXTRA"' > '"$OUT"'/logs/controls_p$2.txt 2>&1
  else '"$P $S"' read --checkpoint $3 --name $1 --out '"$OUT"' --part $2 --parts '"$PARTS $EXTRA"' > '"$OUT"'/logs/$1_p$2.txt 2>&1; fi
  echo "$0 $1 $2 exit $? $(date -u +%H:%M:%S)"'
echo "reads done $(date -u +%H:%M:%S)"
$P $S analyse --dir $OUT --out $OUT/analysis.json $AN > $OUT/logs/analyse.txt 2>&1; echo "analyse exit $?"
echo "ALL_DONE $(date -u +%H:%M:%S)"

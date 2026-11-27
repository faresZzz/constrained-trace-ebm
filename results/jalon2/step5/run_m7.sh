#!/bin/zsh
# Measure 7 (protocol B, "Les mesures"): milestone 1 evaluation on dev (AUROC per kind of fault, and its tables) for
# the 12 step 4 checkpoints, one output folder per checkpoint (A0: milestone 1 eval_dev, already done). Waits for
# the rule-blind read.
cd "$(dirname "$0")/../../.."
until grep -q ALL_DONE results/jalon2/step5/run_blind.log; do sleep 30; done
P=.venv/bin/python; OUT=results/jalon2/step5/m7
echo "start $(date -u +%H:%M:%S)"
for a in a1 a2 a2l a3; do for s in 0 1 2; do
  if [[ $a == a1 ]]; then c=results/jalon2/step4/full/a1_s$s.pt; else c=results/jalon2/step4/full6k/${a}_s$s.pt; fi
  echo "${a}_s$s $c"; done; done |
  xargs -P 6 -L 1 zsh -c "mkdir -p $OUT/\$0; OMP_NUM_THREADS=1 $P -m constrained_trace_ebm.jalon1 evaluate data/corpus_j1 data/corpus_j1/option_e.json \$1 $OUT/\$0 dev > $OUT/\$0/log.txt 2>&1; echo \"\$0 exit \$? \$(date -u +%H:%M:%S)\""
echo "ALL_DONE $(date -u +%H:%M:%S)"

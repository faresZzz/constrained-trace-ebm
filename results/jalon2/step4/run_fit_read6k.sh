#!/bin/zsh
# Solver D on the 200 FIT rows for the 6 000-step checkpoints (journal 26/11). Replaces the last line of
# run_full6k.sh, whose BSD `xargs -I` form fails (replacement too long). No dev.
cd "$(dirname "$0")/../../.."
until grep -q "train done" results/jalon2/step4/run_full6k.log; do sleep 60; done
P=.venv/bin/python; S=scripts/jalon2_step3.py; OUT=results/jalon2/step4/full6k; R=results/jalon2/step4/fit_read6k
echo "start $(date -u +%H:%M:%S)"
for f in $OUT/*.pt; do echo "$f $(basename $f .pt)"; done | xargs -P 8 -L 1 zsh -c "$P $S fit-descend --machines 101 --rows 200 --checkpoint \$0 --out $R/\$1_d.json > $R/log_\$1.txt 2>&1"
ls $R/*.json | wc -l; echo "ALL_DONE $(date -u +%H:%M:%S)"

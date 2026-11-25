#!/bin/sh
# Step 2 run (journal 24/11): repro and draw in parallel; seal only if the repro is byte-identical.
set -u
cd "$(dirname "$0")/../../.."
mkdir -p results/jalon2/step2
.venv/bin/python scripts/jalon2_step2.py repro --out data/corpus_j1_repro > results/jalon2/step2/repro.log 2>&1 &
R=$!
.venv/bin/python scripts/jalon2_step2.py draw > results/jalon2/step2/draw.log 2>&1 &
D=$!
wait $R; RS=$?
wait $D; DS=$?
echo "repro exit $RS, draw exit $DS" > results/jalon2/step2/status.log
if [ $RS -eq 0 ] && [ $DS -eq 0 ]; then
  .venv/bin/python scripts/jalon2_step2.py seal > results/jalon2/step2/seal.log 2>&1
  echo "seal exit $?" >> results/jalon2/step2/status.log
else
  echo "seal not run" >> results/jalon2/step2/status.log
fi

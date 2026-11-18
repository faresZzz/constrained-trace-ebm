#!/usr/bin/env bash
# Jalon 1 diagnosis on one rented card (18/11): the fit test at 32 machines, 2 000 steps, four arms side by side.
# FIT_CANON=1 bash scripts/fit_test_gpu.sh: the same four runs with canonical names (see fit_test_jalon1.py).
set -u
export FIT_CANON=${FIT_CANON:-} FIT_DEVICE=cuda OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
tag=${FIT_CANON:+_canon}
mkdir -p results/jalon1/fit_test
for arm in m2_number m2_marks c0 global; do
  .venv/bin/python scripts/fit_test_jalon1.py "$arm" 2000 32 > "results/jalon1/fit_test/${arm}${tag}_m32_2000.log" 2>&1 &
done
wait
ls results/jalon1/fit_test/*.json

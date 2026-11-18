#!/usr/bin/env bash
# Jalon 1: pack what another server needs to run the float64 evaluation (RunPod or any Linux box).
#   scripts/pack_jalon1_eval.sh results/jalon1/full [m2_number,m2_marks]   ->  results/jalon1/eval_bundle.tar.gz
# The bundle: the committed code (src, pyproject.toml, uv.lock, the runner), the corpus, BUNDLE_COMMIT, and the best
# checkpoint of each run (the rungs stay here). On the server:
#   tar xzf eval_bundle.tar.gz && cd cte && uv sync --frozen && uv pip install -e .
#   uv run python scripts/evaluate_jalon1.py results/jalon1/full --go --parts auto   (every core; see its docstring)
# then bring back results/jalon1/full/eval_* (json, npz, logs, manifest) next to the checkpoints here.
set -euo pipefail
cd "$(dirname "$0")/.."
folder=${1:?checkpoint folder}
arms=${2:-}
if [ -n "$(git status --porcelain --untracked-files=no src scripts pyproject.toml uv.lock)" ]; then
  echo "commit src/, scripts/, pyproject.toml and uv.lock first: the results must name the code that made them" >&2
  exit 1
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/cte/$folder"
git archive HEAD src pyproject.toml uv.lock scripts/evaluate_jalon1.py | tar x -C "$stage/cte"
mkdir -p "$stage/cte/data"; cp -R data/corpus_j1 "$stage/cte/data/"
git rev-parse HEAD > "$stage/cte/BUNDLE_COMMIT"
n=0
for ckpt in "$folder"/*_g0_s*.pt; do
  name=$(basename "$ckpt")
  case "$name" in *_rung*) continue ;; esac
  arm=${name%_g0_s*}
  if [ -n "$arms" ] && [[ ",$arms," != *",$arm,"* ]]; then continue; fi
  cp "$ckpt" "$stage/cte/$folder/"; n=$((n + 1))
done
out=results/jalon1/eval_bundle.tar.gz
tar czf "$out" -C "$stage" cte
echo "$out: $n checkpoints, commit $(cat "$stage/cte/BUNDLE_COMMIT" | cut -c1-7), $(du -h "$out" | cut -f1)"

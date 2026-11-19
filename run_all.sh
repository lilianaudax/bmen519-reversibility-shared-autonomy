#!/usr/bin/env bash
# Reproduce every result and figure.
#   bash run_all.sh [data_dir] [out_dir] [jobs]
set -euo pipefail
DATA=${1:-data/real_data}
OUT=${2:-results_real}
JOBS=${3:-4}
PY=${PYTHON:-python}
cd "$(dirname "$0")"
$PY scripts/run_commit_study.py --data-dir "$DATA" --out "$OUT" --jobs "$JOBS"
$PY scripts/run_experiment.py   --data-dir "$DATA" --out "$OUT" --jobs "$JOBS"
$PY scripts/run_sensitivity.py  --data-dir "$DATA" --out "$OUT" --jobs "$JOBS"
$PY scripts/run_stats.py        --results "$OUT"
$PY scripts/make_figures.py     --results "$OUT" --out figures
echo "done: results in $OUT/, figures in figures/"

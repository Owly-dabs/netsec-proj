#!/usr/bin/env bash
# Re-scores the saved GDN models with fixed, test-set and rolling normalisation,
# then runs the boiling-frog experiment. Trains a model only if none is saved.
set -uo pipefail
PY=.venv/bin/python
[[ -x $PY ]] || PY=.venv/Scripts/python.exe

score() {
  local ds=$1 seed=$2 tag=$3; shift 3
  if [[ -f models/${ds}_gdn_s${seed}.pkl ]]; then
    $PY -m swatad.run --dataset "$ds" --model gdn --seed "$seed" --reuse --reuse-tag "" ${tag:+--tag "$tag"} "$@" \
      || echo "FAILED ${ds}_gdn${tag}_s${seed}"
  else
    $PY -m swatad.run --dataset "$ds" --model gdn --seed "$seed" ${tag:+--tag "$tag"} "$@" \
      || echo "FAILED ${ds}_gdn${tag}_s${seed}"
  fi
}

for seed in 0 1 2; do
  score swat $seed ""
  score swat $seed _teststats --norm-stats test
  score swat $seed _rolling --norm-stats rolling
  [[ -f data/processed/wadi_test.parquet ]] && score wadi $seed _rolling --norm-stats rolling
done
$PY scripts/boiling_frog.py || echo "FAILED boiling_frog"
$PY scripts/report.py > /dev/null && $PY scripts/figures.py
echo ALL_DONE

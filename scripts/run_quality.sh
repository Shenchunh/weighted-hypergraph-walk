#!/usr/bin/env bash
# Walk affinities and coarsening quality. Usage: scripts/run_quality.sh [OUTDIR]
set -euo pipefail
OUT=${1:-results/quality}
WEE=${WEE:-./wee_walk.exe}
PY=${PY:-python}
GRAPHS=${GRAPHS:-"ibm01 ibm02 ibm03 Titan01 Titan02 Titan03"}
WALK="--steps 30 --walkers 64 --restart 0.15 --repeats 10 --small-scan 16"
declare -A CFG=( [EE]="" [WE_a1]="--alpha 1" [a-1]="--alpha -1"
                 [EDVW_b-1]="--gamma-degree -1" [EDVW_b1]="--gamma-degree 1" )
ORDER="EE WE_a1 a-1 EDVW_b-1 EDVW_b1"
mkdir -p "$OUT/aff"
rm -f "$OUT/quality.csv"
for g in $GRAPHS; do
  args=()
  for c in $ORDER; do
    f="$OUT/aff/${g}_${c}.csv"
    [[ -s "$f" ]] || $WEE "data/$g.hgr" $WALK ${CFG[$c]} -o "$f" > /dev/null
    args+=("$c=$f")
  done
  $PY scripts/eval_coarsen.py "data/$g.hgr" "$OUT/quality.csv" "${args[@]}" \
      --ratio 4 --cap 16 --k 2 --eps 0.02 --seeds 5
done

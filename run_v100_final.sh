#!/usr/bin/env bash
# Verify and benchmark split/packed tables and direct scan on the V100S.
#   ./run_v100_final.sh
#   STAGES="bench" TRIALS=3 ./run_v100_final.sh
# verify: one-step z-test on ibm01, 5 models x {packed, split, scan16}.
# bench:  6 graphs x 5 trials; ee_walk, EE/alpha=1/alpha=-1 x {split, packed},
#         EDVW d and d^-2 x {split, packed, scan16, scan64}.
# Output: env.txt, build.log, verify.{log,csv}, bench.{log,csv}, summary.csv.
set -euo pipefail
cd "$(dirname "$0")"

CUDA_ARCH=${CUDA_ARCH:-sm_70}
DATA=${DATA:-data}
GRAPHS=${GRAPHS:-"ibm01 ibm02 ibm03 Titan01 Titan02 Titan03"}
STAGES=${STAGES:-"build verify bench"}
TRIALS=${TRIALS:-5}
VERIFY_GRAPH=${VERIFY_GRAPH:-ibm01}
WALK="--steps 30 --walkers 64 --repeats 10 --restart 0.15"
OUT=${OUT:-results/v100_final_$(date +%Y%m%d_%H%M%S)}
EXT=""; [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]] && EXT=".exe"
EE=${EE:-./ee_walk$EXT}
WEE=${WEE:-./wee_walk$EXT}

MODELS=(
  "EE|"
  "WE_a1|--alpha 1"
  "a-1|--alpha -1"
  "edvw_deg1|--gamma-degree 1"
  "edvw_deg-2_a1|--gamma-degree -2 --alpha 1"
)
VARIANTS=(
  "packed|"
  "split|--unpacked"
  "scan16|--small-scan 16"
  "scan64|--small-scan 64"
)

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
grab() { sed -n "s/$1/\\1/p" <<< "$2" | head -1; }
mkdir -p "$OUT"

# GPU: least-used device
if [[ -z "${GPU:-}" || "$GPU" == auto ]]; then
  GPU=0
  command -v nvidia-smi >/dev/null && GPU=$(nvidia-smi \
      --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits |
      sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1 | tr -d ' ')
fi
export CUDA_VISIBLE_DEVICES=$GPU
log "GPU $GPU, arch $CUDA_ARCH -> $OUT"
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"
  echo "CUDA_VISIBLE_DEVICES=$GPU CUDA_ARCH=$CUDA_ARCH TRIALS=$TRIALS WALK=$WALK"
  command -v nvidia-smi >/dev/null && nvidia-smi \
      --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,utilization.gpu --format=csv
  command -v nvcc >/dev/null && nvcc --version | tail -2
  echo "--- source checksums"; md5sum src/*.cu include/* 2>/dev/null || true
} > "$OUT/env.txt"

# build
if has_stage build; then
  command -v nvcc >/dev/null || { echo "nvcc not found (try: module load cuda)"; exit 1; }
  log "build"
  make clean >/dev/null
  make all CUDA_ARCH="$CUDA_ARCH" 2>&1 | tee "$OUT/build.log"
fi
for b in "$EE" "$WEE"; do [[ -x "$b" ]] || { echo "missing $b"; exit 1; }; done
{ "$WEE" 2>&1 || true; } | grep -q -- "--small-scan" || { echo "$WEE is an old build (no --small-scan)"; exit 1; }

# verify
if has_stage verify; then
  vg="$DATA/$VERIFY_GRAPH.hgr"; [[ -f "$vg" ]] || { echo "missing $vg"; exit 1; }
  echo "graph,model,variant,pairs,max_abs_err,noise_floor_3sigma,mean_z2,pct_z_gt3,fallbacks,result" > "$OUT/verify.csv"
  : > "$OUT/verify.log"
  for m in "${MODELS[@]}"; do
    IFS='|' read -r ml margs <<< "$m"
    for v in "packed|" "split|--unpacked" "scan16|--small-scan 16"; do
      IFS='|' read -r vl vargs <<< "$v"
      o=$("$WEE" "$vg" --maxcard 1000000 --verify --repeats 25 $margs $vargs 2>&1) || true
      printf '=== %s %s %s\n%s\n\n' "$VERIFY_GRAPH" "$ml" "$vl" "$o" >> "$OUT/verify.log"
      res=$(grep -q "RESULT: PASS" <<< "$o" && echo PASS || echo FAIL)
      fb=$(grab '.*exact-scan fallbacks *: *\([0-9]*\).*' "$o")
      echo "$VERIFY_GRAPH,$ml,$vl,$(grab '.*pairs compared *: *\([0-9]*\).*' "$o"),$(grab '.*max  |empirical - analytic| : *\([0-9.e-]*\).*' "$o"),$(grab '.*noise floor: *\([0-9.e-]*\).*' "$o"),$(grab '.*mean z^2 (exact sampler ~1) : *\([0-9.]*\).*' "$o"),$(grab '.*|z|>3: *\([0-9.]*\)%.*' "$o"),${fb:-0},$res" >> "$OUT/verify.csv"
      log "verify $ml $vl -> $res"
    done
  done
fi

# bench
if has_stage bench; then
  echo "graph,config,variant,trial,event_ms,gsteps_per_s,fallbacks" > "$OUT/bench.csv"
  : > "$OUT/bench.log"
  one() {   # one <graph> <config> <variant> <trial> <cmd...>
    local g=$1 c=$2 v=$3 t=$4; shift 4
    local o
    o=$("$@" 2>&1) || { log "FAILED $g $c $v"; printf '%s\n' "$o" >> "$OUT/bench.log"; return 0; }
    printf '=== %s %s %s %s\n%s\n\n' "$g" "$c" "$v" "$t" "$o" >> "$OUT/bench.log"
    local fb; fb=$(grab '.*exact-scan fallbacks *: *\([0-9]*\).*' "$o")
    echo "$g,$c,$v,$t,$(grab '.*CUDA event elapsed *: *\([0-9.]*\).*' "$o"),$(grab '.*logical throughput (evt) : *\([0-9.]*\).*' "$o"),${fb:-0}" >> "$OUT/bench.csv"
  }
  for g in $GRAPHS; do
    f="$DATA/$g.hgr"; [[ -f "$f" ]] || { log "skip $g"; continue; }
    "$WEE" "$f" $WALK --repeats 1 >/dev/null 2>&1 || true        # warm-up
    for t in $(seq 1 "$TRIALS"); do
      one "$g" ee_walk baseline "$t" "$EE" "$f" $WALK --seed $((42 + t))
      for m in "${MODELS[@]}"; do
        IFS='|' read -r ml margs <<< "$m"
        for v in "${VARIANTS[@]}"; do
          IFS='|' read -r vl vargs <<< "$v"
          [[ "$ml" != edvw* && "$vl" == scan* ]] && continue
          one "$g" "$ml" "$vl" "$t" "$WEE" "$f" $WALK --seed $((42 + t)) $margs $vargs
        done
      done
    done
    log "bench $g done"
  done

  awk -F, 'NR > 1 && $5 != "" { k = $1 "," $2 "," $3; v[k] = v[k] " " $5; g[k] = $1
             if (!(k in ord)) ord[k] = ++n }
    function median(s,   a, m, i, j, t) {
      m = split(s, a, " ")
      for (i = 2; i <= m; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] + 0 > t + 0; j--) a[j + 1] = a[j]; a[j + 1] = t }
      return (m % 2) ? a[(m + 1) / 2] : (a[m / 2] + a[m / 2 + 1]) / 2 }
    END { for (k in v) med[k] = median(v[k])
          for (k in ord) key[ord[k]] = k
          print "graph,config,variant,median_ms,ratio_to_ee_walk"
          for (i = 1; i <= n; i++) { k = key[i]; b = med[g[k] ",ee_walk,baseline"]
            printf "%s,%.3f,%s\n", k, med[k], (b > 0 ? sprintf("%.3f", med[k] / b) : "") } }' \
    "$OUT/bench.csv" > "$OUT/summary.csv"
  column -s, -t < "$OUT/summary.csv" 2>/dev/null || cat "$OUT/summary.csv"
fi

tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")" || true
log "done -> $OUT  (archive: $OUT.tar.gz)"

#!/usr/bin/env bash
# Build, verify and benchmark ee_walk vs wee_walk.
#   ./run_microway.sh
#   GRAPHS="ibm01" STAGES="bench" TRIALS=10 ./run_microway.sh
# Env: CUDA_ARCH (sm_70), GPU (auto), DATA (data), GRAPHS, STAGES (build verify bench),
#      TRIALS (5), STEPS/WALKERS/REPEATS/RESTART (30/64/10/0.15), VERIFY_GRAPH (ibm01), OUT.
# Output: env.txt, verify.{log,csv}, bench.{log,csv}, summary.csv (median ms, ratio to ee_walk).
set -euo pipefail
cd "$(dirname "$0")"

CUDA_ARCH=${CUDA_ARCH:-sm_70}
DATA=${DATA:-data}
GRAPHS=${GRAPHS:-"ibm01 ibm02 ibm03 Titan01 Titan02 Titan03"}
STAGES=${STAGES:-"build verify bench"}
TRIALS=${TRIALS:-5}
STEPS=${STEPS:-30}
WALKERS=${WALKERS:-64}
REPEATS=${REPEATS:-10}
RESTART=${RESTART:-0.15}
VERIFY_GRAPH=${VERIFY_GRAPH:-ibm01}
OUT=${OUT:-results/$(hostname -s 2>/dev/null || hostname)_$(date +%Y%m%d_%H%M%S)}
EXT=""; [[ "$(uname -s)" == MINGW* || "$(uname -s)" == MSYS* ]] && EXT=".exe"
EE=${EE:-./ee_walk$EXT}
WEE=${WEE:-./wee_walk$EXT}

# Benchmark configurations: "<label>|<binary>|<extra args>"
CONFIGS=(
  "ee_walk|$EE|"
  "wee_EE|$WEE|"
  "wee_WE_a1|$WEE|--alpha 1"
  "wee_a-1|$WEE|--alpha -1"
  "wee_hmetisw|$WEE|--hmetis-weights"
  "wee_edvw_deg1|$WEE|--gamma-degree 1"
  "wee_edvw_deg-2_a1|$WEE|--gamma-degree -2 --alpha 1"
)
# Correctness configurations for wee_walk --verify
VCONFIGS=(
  "EE|"
  "WE_a1|--alpha 1"
  "a-1|--alpha -1"
  "edvw_deg1|--gamma-degree 1"
  "edvw_deg-2_a1|--gamma-degree -2 --alpha 1"
)

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "[$(date +%H:%M:%S)] $*"; }

mkdir -p "$OUT"

# pick a GPU
if [[ -z "${GPU:-}" || "$GPU" == auto ]]; then
  if command -v nvidia-smi >/dev/null; then
    GPU=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
            --format=csv,noheader,nounits |
          sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1 | tr -d ' ')
  else
    GPU=0
  fi
fi
export CUDA_VISIBLE_DEVICES=$GPU
log "using GPU $GPU, arch $CUDA_ARCH, output -> $OUT"

{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "CUDA_VISIBLE_DEVICES=$GPU  CUDA_ARCH=$CUDA_ARCH"
  echo "STEPS=$STEPS WALKERS=$WALKERS REPEATS=$REPEATS RESTART=$RESTART TRIALS=$TRIALS"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm --format=csv
  command -v nvcc >/dev/null && nvcc --version | tail -2
  echo "--- source checksums"
  (md5sum src/*.cu include/* 2>/dev/null || true)
} > "$OUT/env.txt"

# build
if has_stage build; then
  command -v nvcc >/dev/null || { echo "nvcc not found (try: module load cuda)"; exit 1; }
  log "building ee_walk and wee_walk"
  make clean >/dev/null
  make all CUDA_ARCH="$CUDA_ARCH" 2>&1 | tee "$OUT/build.log"
fi
for b in "$EE" "$WEE"; do [[ -x "$b" ]] || { echo "missing $b -- run the build stage"; exit 1; }; done

# verify
if has_stage verify; then
  vg="$DATA/$VERIFY_GRAPH.hgr"
  [[ -f "$vg" ]] || { echo "verify graph $vg not found"; exit 1; }
  echo "graph,config,pairs,max_abs_err,noise_floor_3sigma,mean_z2,pct_z_gt3,fallbacks,result" > "$OUT/verify.csv"
  : > "$OUT/verify.log"
  for vc in "${VCONFIGS[@]}"; do
    IFS='|' read -r label args <<< "$vc"
    log "verify $VERIFY_GRAPH $label"
    o=$("$WEE" "$vg" --maxcard 1000000 --verify --repeats 25 $args 2>&1) || true
    printf '=== %s %s\n%s\n\n' "$VERIFY_GRAPH" "$label" "$o" >> "$OUT/verify.log"
    pairs=$(sed -n 's/.*pairs compared *: *\([0-9]*\).*/\1/p' <<< "$o")
    maxe=$(sed -n 's/.*max  |empirical - analytic| : *\([0-9.]*\).*/\1/p' <<< "$o")
    flo=$(sed -n 's/.*noise floor: *\([0-9.]*\).*/\1/p' <<< "$o")
    z2=$(sed -n 's/.*mean z^2 (exact sampler ~1) : *\([0-9.]*\).*/\1/p' <<< "$o")
    p3=$(sed -n 's/.*|z|>3: *\([0-9.]*\)%.*/\1/p' <<< "$o")
    fb=$(sed -n 's/.*exact-scan fallbacks *: *\([0-9]*\).*/\1/p' <<< "$o"); fb=${fb:-0}
    res=$(grep -q "RESULT: PASS" <<< "$o" && echo PASS || echo FAIL)
    echo "$VERIFY_GRAPH,$label,$pairs,$maxe,$flo,$z2,$p3,$fb,$res" >> "$OUT/verify.csv"
    log "  -> $res  (mean z^2 $z2)"
  done
  "$EE" "$vg" --maxcard 1000000 --verify --repeats 25 >> "$OUT/verify.log" 2>&1 || true
fi

# bench
if has_stage bench; then
  echo "graph,vertices,hyperedges,pins,config,trial,event_ms,wall_ms,gsteps_per_s,fallbacks" > "$OUT/bench.csv"
  : > "$OUT/bench.log"
  for g in $GRAPHS; do
    f="$DATA/$g.hgr"
    if [[ ! -f "$f" ]]; then log "skip $g (no $f)"; continue; fi
    for c in "${CONFIGS[@]}"; do
      IFS='|' read -r label bin args <<< "$c"
      # warm-up
      "$bin" "$f" --steps "$STEPS" --walkers "$WALKERS" --repeats 1 --restart "$RESTART" $args >/dev/null 2>&1 || true
      for t in $(seq 1 "$TRIALS"); do
        o=$("$bin" "$f" --steps "$STEPS" --walkers "$WALKERS" --repeats "$REPEATS" \
              --restart "$RESTART" --seed $((42 + t)) $args 2>&1) || { log "FAILED $g $label"; echo "$o" >> "$OUT/bench.log"; continue; }
        printf '=== %s %s trial %s\n%s\n\n' "$g" "$label" "$t" "$o" >> "$OUT/bench.log"
        read -r nv ne np < <(sed -n 's/^ *\([0-9]*\) vertices, \([0-9]*\) hyperedges, \([0-9]*\) pins.*/\1 \2 \3/p' <<< "$o" | head -1)
        evt=$(sed -n 's/.*CUDA event elapsed *: *\([0-9.]*\).*/\1/p' <<< "$o")
        wall=$(sed -n 's/.*wall time (timed workflow): *\([0-9.]*\).*/\1/p' <<< "$o")
        gs=$(sed -n 's/.*logical throughput (evt) : *\([0-9.]*\).*/\1/p' <<< "$o")
        fb=$(sed -n 's/.*exact-scan fallbacks *: *\([0-9]*\).*/\1/p' <<< "$o"); fb=${fb:-0}
        echo "$g,$nv,$ne,$np,$label,$t,$evt,$wall,$gs,$fb" >> "$OUT/bench.csv"
      done
      log "bench $g $label done"
    done
  done

  # median per (graph, config) and slowdown vs ee_walk
  awk -F, 'NR > 1 { k = $1 "," $5; v[k] = v[k] " " $7; if (!(k in ord)) ord[k] = ++n; g[k] = $1; c[k] = $5 }
    function median(s,   a, m, i, j, t) {
      m = split(s, a, " ")
      for (i = 2; i <= m; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] + 0 > t + 0; j--) a[j + 1] = a[j]; a[j + 1] = t }
      return (m % 2) ? a[(m + 1) / 2] : (a[m / 2] + a[m / 2 + 1]) / 2
    }
    END {
      for (k in v) med[k] = median(v[k])
      print "graph,config,median_event_ms,slowdown_vs_ee_walk"
      n2 = 0; for (k in ord) keys[++n2] = k
      for (i = 2; i <= n2; i++) { t = keys[i]; for (j = i - 1; j >= 1 && ord[keys[j]] > ord[t]; j--) keys[j + 1] = keys[j]; keys[j + 1] = t }
      for (i = 1; i <= n2; i++) {
        k = keys[i]; b = med[g[k] ",ee_walk"]
        printf "%s,%s,%.3f,%s\n", g[k], c[k], med[k], (b > 0 ? sprintf("%.3f", med[k] / b) : "")
      }
    }' "$OUT/bench.csv" > "$OUT/summary.csv"
  log "summary:"
  column -s, -t < "$OUT/summary.csv" 2>/dev/null || cat "$OUT/summary.csv"
fi

log "done -> $OUT"

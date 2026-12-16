#!/usr/bin/env bash
# ee_walk/wee_walk vs FlowWalker on the same GPU and inputs.
#   bash run_flowwalker_v100.sh
#   STAGES="bench" TRIALS=3 bash run_flowwalker_v100.sh
# 64 walkers per vertex, 30 vertex steps (60 hops on the star expansion), no restart.
# FlowWalker input: star expansion with s(e) on cell->net and gamma_e(u) on net->cell.
# Output: env.txt, build.log, check.log, bench.{log,csv}, summary.csv.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD

ARCH=${ARCH:-sm_70}
GRAPHS=${GRAPHS:-"ibm01 ibm02 ibm03 Titan01 Titan02 Titan03"}
STAGES=${STAGES:-"build check bench"}
TRIALS=${TRIALS:-5}
OUT=${OUT:-$ROOT/results/fw_v100_$(date +%Y%m%d_%H%M%S)}
W=64; L=30; HOPS=$((2 * L))
MODELS=(
  "EE|"
  "WE_a1|--alpha 1"
  "a-1|--alpha -1"
  "edvw_deg1|--gamma-degree 1"
  "edvw_deg-2_a1|--gamma-degree -2 --alpha 1"
)
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }
log() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p "$OUT"

# GPU
if [[ -z "${GPU:-}" || "$GPU" == auto ]]; then
  GPU=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits |
        sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1 | tr -d ' ')
fi
export CUDA_VISIBLE_DEVICES=$GPU
log "GPU $GPU, arch $ARCH -> $OUT"
{
  echo "date: $(date -Is)"; echo "host: $(hostname)"; echo "GPU=$GPU ARCH=$ARCH TRIALS=$TRIALS W=$W L=$L"
  nvidia-smi --query-gpu=index,name,driver_version,utilization.gpu,memory.used --format=csv
  nvcc --version | tail -2
} > "$OUT/env.txt"

# build
GF=$ROOT/gflags_install
gflags_flags() {
  for d in /usr/include /usr/local/include ${CONDA_PREFIX:+$CONDA_PREFIX/include}; do
    if [[ -f $d/gflags/gflags.h ]]; then echo "-I$d -L${d%/include}/lib -L${d%/include}/lib64"; return; fi
  done
  if [[ -f $GF/include/gflags/gflags.h ]]; then echo "-I$GF/include -L$GF/lib -L$GF/lib64"; return; fi
  echo ""
}
if has_stage build; then
  command -v nvcc >/dev/null || { echo "nvcc not found (try: module load cuda)"; exit 1; }
  : > "$OUT/build.log"
  if [[ -z "$(gflags_flags)" ]]; then
    log "gflags not installed: building bundled gflags 2.2.2 into $GF"
    if ! command -v cmake >/dev/null; then
      type module >/dev/null 2>&1 && module load cmake 2>/dev/null || true
    fi
    if ! command -v cmake >/dev/null; then
      python3 -m pip install --user cmake >> "$OUT/build.log" 2>&1; export PATH=$HOME/.local/bin:$PATH
    fi
    rm -rf gflags-2.2.2 gflags_build && tar xzf gflags-2.2.2.tar.gz
    cmake -S gflags-2.2.2 -B gflags_build -DCMAKE_INSTALL_PREFIX="$GF" -DBUILD_SHARED_LIBS=OFF \
          -DBUILD_STATIC_LIBS=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
          -DCMAKE_BUILD_TYPE=Release >> "$OUT/build.log" 2>&1
    cmake --build gflags_build -j 8 >> "$OUT/build.log" 2>&1
    cmake --install gflags_build >> "$OUT/build.log" 2>&1
  fi
  GFF=$(gflags_flags); [[ -n "$GFF" ]] || { echo "gflags build failed, see $OUT/build.log"; exit 1; }
  log "build FlowWalker ($GFF)"
  nvcc -std=c++14 -O3 -arch="$ARCH" -rdc=true -maxrregcount=32 -lineinfo -Xcompiler -fopenmp \
       -Iflowwalker/include $GFF flowwalker/src/main.cu flowwalker/src/util.cu flowwalker/src/walk.cu \
       -o flowwalker/flowwalker -lgflags -lcurand -lcudadevrt -lpthread -lgomp >> "$OUT/build.log" 2>&1 \
    || { tail -30 "$OUT/build.log"; exit 1; }
  log "build ee_walk / wee_walk"
  make -C wee clean >/dev/null; make -C wee all CUDA_ARCH="$ARCH" >> "$OUT/build.log" 2>&1 \
    || { tail -30 "$OUT/build.log"; exit 1; }
fi
FW=$ROOT/flowwalker/flowwalker; EE=$ROOT/wee/ee_walk; WEE=$ROOT/wee/wee_walk
for b in "$FW" "$EE" "$WEE"; do [[ -x $b ]] || { echo "missing $b"; exit 1; }; done

# model directories share the graph structure of EE
for g in $GRAPHS; do for m in "${MODELS[@]}"; do ml=${m%%|*}; [[ $ml == EE ]] && continue
  for f in xadj edge label; do ln -sf ../EE/g_$f.bin "fwdata/$g/$ml/g_$f.bin"; done; done; done
nv() { head -1 "wee/data/$1.hgr" | awk '{print $2}'; }

# check: every FlowWalker walk has the full length
if has_stage check; then
  : > "$OUT/check.log"
  for g in $GRAPHS; do
    V=$(nv "$g"); N=$((W * V))
    o=$("$FW" --input "fwdata/$g/EE/g" --deepwalk --seq --startmod="$V" --n="$N" --d="$HOPS" --printworkload 2>&1)
    printf '=== %s\n%s\n\n' "$g" "$o" >> "$OUT/check.log"
    got=$(sed -n 's/Total sampled vertex: \([0-9]*\).*/\1/p' <<< "$o")
    log "check $g: sampled hops $got, expected $((N * HOPS))"
  done
fi

# bench
if has_stage bench; then
  echo "graph,system,model,variant,trial,ms" > "$OUT/bench.csv"; : > "$OUT/bench.log"
  rec() {  # rec graph system model variant trial ms output
    printf '=== %s %s %s %s %s\n%s\n\n' "$1" "$2" "$3" "$4" "$5" "$7" >> "$OUT/bench.log"
    echo "$1,$2,$3,$4,$5,$6" >> "$OUT/bench.csv"
  }
  for g in $GRAPHS; do
    V=$(nv "$g"); N=$((W * V)); H="wee/data/$g.hgr"
    OURS="--steps $L --walkers $W --repeats 1 --restart 0"
    "$WEE" "$H" $OURS >/dev/null 2>&1 || true                      # warm-up
    "$FW" --input "fwdata/$g/EE/g" --deepwalk --seq --startmod="$V" --n="$N" --d="$HOPS" >/dev/null 2>&1 || true
    for t in $(seq 1 "$TRIALS"); do
      o=$("$EE" "$H" $OURS --seed $((42 + t)) 2>&1) || true
      rec "$g" ours EE ee_walk "$t" "$(sed -n 's/.*CUDA event elapsed *: *\([0-9.]*\).*/\1/p' <<< "$o")" "$o"
      for m in "${MODELS[@]}"; do
        IFS='|' read -r ml ma <<< "$m"
        o=$("$WEE" "$H" $OURS --seed $((42 + t)) $ma 2>&1) || true
        rec "$g" ours "$ml" wee_packed "$t" "$(sed -n 's/.*CUDA event elapsed *: *\([0-9.]*\).*/\1/p' <<< "$o")" "$o"
        for v in "zprs|" "dprs|--dprs"; do
          IFS='|' read -r vl va <<< "$v"
          o=$("$FW" --input "fwdata/$g/$ml/g" --deepwalk --seq --startmod="$V" --n="$N" --d="$HOPS" $va 2>&1) || true
          rec "$g" flowwalker "$ml" "$vl" "$t" "$(sed -n 's/^FW_SAMPLE_TIME_MS \([0-9.]*\).*/\1/p' <<< "$o")" "$o"
        done
      done
    done
    log "bench $g done"
  done
  awk -F, 'NR > 1 && $6 != "" { k = $1 "," $2 "," $3 "," $4; v[k] = v[k] " " $6; if (!(k in o)) o[k] = ++n }
    function med(s,  a, m, i, j, t) { m = split(s, a, " ")
      for (i = 2; i <= m; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] + 0 > t + 0; j--) a[j + 1] = a[j]; a[j + 1] = t }
      return (m % 2) ? a[(m + 1) / 2] : (a[m / 2] + a[m / 2 + 1]) / 2 }
    END { print "graph,system,model,variant,median_ms,runs"
          for (k in o) key[o[k]] = k
          for (i = 1; i <= n; i++) { k = key[i]; c = split(v[k], z, " "); printf "%s,%.3f,%d\n", k, med(v[k]), c } }' \
    "$OUT/bench.csv" > "$OUT/summary.csv"
  column -s, -t < "$OUT/summary.csv" 2>/dev/null || cat "$OUT/summary.csv"
fi
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv >> "$OUT/env.txt"
tar czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")" || true
log "done -> $OUT.tar.gz"

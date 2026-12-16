# Weighted hypergraph random walks on the GPU

`ee_walk` is the Equal-Edges (EE) baseline. `wee_walk` is the unified weighted walk.
This file lists the steps that reproduce the experiments in the report.

## Requirements

- Linux, CUDA 11 or newer, GPU with compute capability 7.0 or newer
- Python 3 with `numpy`; the coarsening study also needs `mtkahypar==1.7.1`

The report uses a Tesla V100S (CUDA 11.6, `sm_70`) and an RTX 4050 Laptop (CUDA 12.9, `sm_89`).
The six netlists are in `data/`.

## Build and check

```bash
make CUDA_ARCH=sm_70      # sm_89 for RTX 40xx
make verify-weighted      # every run should print RESULT: PASS
```

## Experiments

| Report | Command | Output |
|---|---|---|
| Table III, Fig. 3 (left) | `python scripts/graph_stats.py data/*.hgr` | printed |
| Table IV (V100S), Table V, Fig. 2 | `bash run_microway.sh` | `results/<host>_<time>/` |
| Table VIII | `bash run_v100_final.sh` | `results/v100_final_<time>/` |
| Table VII | see "RTX 4050" | `rtx4050.csv` |
| Table IX | see "FlowWalker" | `results/fw_v100_<time>/` |
| Table X, Fig. 4 | `WEE=./wee_walk bash scripts/run_quality.sh` | `results/quality/quality.csv` |

`verify.csv` holds the one-step z-tests and `summary.csv` the median times and ratios to `ee_walk`.
Both run scripts build the code and pick the least used GPU.
Set `CUDA_ARCH`, `GPU`, `GRAPHS`, `TRIALS` or `STAGES` to change a run, for example:

```bash
GRAPHS="ibm01" TRIALS=1 bash run_microway.sh
```

Settings: 30 steps, 64 walkers per vertex, 10 repeats, restart 0.15, 5 trials.
`run_quality.sh` writes about 1 GB of affinity files.

### RTX 4050 (Windows)

```bat
nvcc -std=c++14 -O3 -arch=sm_89 -Iinclude src/main.cu -o ee_walk_sm89.exe
nvcc -std=c++17 -O3 -arch=sm_89 -Iinclude src/main_weighted.cu -o wee_walk.exe
python scripts/bench_local.py rtx4050.csv 3
```

For the RTX 4050 columns of Table IV, run `wee_walk.exe` with `--maxcard 1000000 --verify`
on `data/ibm01.hgr`, once per model below.

### FlowWalker

Run in an empty directory. `REPO` is the path of this repository.

```bash
REPO=/path/to/weighted-hypergraph-walk
ln -s "$REPO" wee
git clone https://github.com/junyimei/flowwalker-artifact flowwalker
git -C flowwalker apply "$REPO/scripts/flowwalker_bench.patch"
wget -O gflags-2.2.2.tar.gz https://github.com/gflags/gflags/archive/refs/tags/v2.2.2.tar.gz
cp "$REPO/scripts/run_flowwalker_v100.sh" .

for g in ibm01 ibm02 ibm03 Titan01 Titan02 Titan03; do
  conv() { mkdir -p "fwdata/$g/$1"; python wee/scripts/hgr2flowwalker.py "wee/data/$g.hgr" "fwdata/$g/$1/g" "${@:2}"; }
  conv EE
  conv WE_a1         --alpha 1
  conv a-1           --alpha -1
  conv edvw_deg1     --gamma-degree 1
  conv edvw_deg-2_a1 --gamma-degree -2 --alpha 1
done

GRAPHS="ibm01 ibm02 ibm03" TRIALS=5 bash run_flowwalker_v100.sh
GRAPHS="Titan01"           TRIALS=3 bash run_flowwalker_v100.sh
GRAPHS="Titan02 Titan03"   TRIALS=1 bash run_flowwalker_v100.sh
```

## Walk models

| Model | Options of `wee_walk` |
|---|---|
| EE | none |
| α = 1 (WE) | `--alpha 1` |
| α = −1 | `--alpha -1` |
| EDVW, γ = d | `--gamma-degree 1` |
| EDVW, γ = d⁻², α = 1 | `--gamma-degree -2 --alpha 1` |

`--unpacked` selects split tables. `--small-scan T` scans nets with at most `T` pins directly.

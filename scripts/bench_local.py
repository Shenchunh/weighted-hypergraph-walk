"""Benchmark ee_walk and wee_walk variants on the local GPU.

Usage: python scripts/bench_local.py OUT.csv [trials]
"""
import csv, re, subprocess, sys

TRIALS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
GRAPHS = ["ibm01", "ibm02", "ibm03", "Titan01", "Titan02", "Titan03"]
WALK = ["--steps", "30", "--walkers", "64", "--restart", "0.15", "--repeats", "10"]
CONFIGS = {"EE": [], "a-1": ["--alpha", "-1"],
           "edvw_deg1": ["--gamma-degree", "1"],
           "edvw_deg-2_a1": ["--gamma-degree", "-2", "--alpha", "1"]}
VARIANTS = {"split": ["--unpacked"], "packed": [],
            "packed_s16": ["--small-scan", "16"], "packed_s64": ["--small-scan", "64"]}

def run(cmd):
    o = subprocess.run(cmd, capture_output=True, text=True).stdout
    ms = float(re.search(r"CUDA event elapsed\s*:\s*([\d.]+)", o).group(1))
    fb = re.search(r"exact-scan fallbacks\s*:\s*(\d+)", o)
    return ms, int(fb.group(1)) if fb else 0

with open(sys.argv[1], "w", newline="") as f:
    w = csv.writer(f); w.writerow(["graph", "config", "variant", "trial", "event_ms", "fallbacks"])
    for g in GRAPHS:
        h = f"data/{g}.hgr"
        for t in range(TRIALS):
            w.writerow([g, "ee_walk", "baseline", t, *run(["./ee_walk_sm89.exe", h, *WALK])])
            for c, ca in CONFIGS.items():
                for v, va in VARIANTS.items():
                    if not c.startswith("edvw") and "_s" in v:
                        continue
                    w.writerow([g, c, v, t, *run(["./wee_walk.exe", h, *WALK, *ca, *va])])
            f.flush()
        print(g, "done", flush=True)

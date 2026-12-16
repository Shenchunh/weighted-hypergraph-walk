"""Coarsening quality of vertex-pair scores (heavy-edge or walk affinities).

Metrics: cut nets, mean conductance, Mt-KaHyPar cut after projection and one V-cycle.
Usage: python eval_coarsen.py GRAPH.hgr OUT.csv label=walk.csv [...]
       [--ratio 4] [--cap 16] [--k 2] [--eps 0.02] [--seeds 5] [--maxcard 256]
"""
import argparse, csv, sys, time
import numpy as np
import mtkahypar


def read_hgr(path):
    with open(path) as f:
        head = f.readline().split()
        m, n = int(head[0]), int(head[1])
        fmt = int(head[2]) if len(head) > 2 else 0
        nets = []
        for _ in range(m):
            tok = f.readline().split()
            if fmt in (1, 11):
                tok = tok[1:]
            pins = sorted({int(t) - 1 for t in tok})
            nets.append(pins)
    return n, [e for e in nets if len(e) >= 2]


def heavy_edge_pairs(n, nets, maxcard):
    acc = {}
    for e in nets:
        k = len(e)
        if k > maxcard:
            continue
        w = 1.0 / (k - 1)
        for i in range(k):
            a = e[i]
            for j in range(i + 1, k):
                key = a * n + e[j]
                acc[key] = acc.get(key, 0.0) + w
    keys = np.fromiter(acc.keys(), dtype=np.int64, count=len(acc))
    vals = np.fromiter(acc.values(), dtype=np.float64, count=len(acc))
    return keys // n, keys % n, vals


def walk_pairs(n, path):
    d = np.loadtxt(path, delimiter=",", comments=["#", "src"],
                   usecols=(0, 1, 3), dtype=np.float64, ndmin=2)
    if d.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    u = d[:, 0].astype(np.int64) - 1
    v = d[:, 1].astype(np.int64) - 1
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    key = lo * n + hi
    order = np.argsort(key, kind="stable")
    key, p = key[order], d[order, 2]
    uk, start = np.unique(key, return_index=True)
    s = np.add.reduceat(p, start)          # p(u->v) + p(v->u)
    return uk // n, uk % n, s


def agglomerate(n, a, b, score, target, cap):
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    clusters = n
    for i in np.argsort(-score, kind="stable"):
        if clusters <= target:
            break
        ra, rb = find(a[i]), find(b[i])
        if ra == rb or size[ra] + size[rb] > cap:
            continue
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]
        clusters -= 1
    roots = np.array([find(x) for x in range(n)])
    _, cid = np.unique(roots, return_inverse=True)
    return cid


def metrics(n, nets, cid):
    nc = cid.max() + 1
    deg = np.zeros(n, dtype=np.int64)
    for e in nets:
        deg[e] += 1
    vol = np.bincount(cid, weights=deg, minlength=nc)
    total = deg.sum()
    cut = np.zeros(nc)
    coarse, cut_nets = [], 0
    for e in nets:
        cs = np.unique(cid[e])
        if len(cs) > 1:
            cut_nets += 1
            cut[cs] += 1
            coarse.append(cs.tolist())
    den = np.minimum(vol, total - vol)
    phi = np.where(den > 0, cut / np.maximum(den, 1), 0.0)
    return nc, cut_nets, phi.mean(), coarse


def partition(n, nets, cid, coarse, k, eps, seeds, mtk):
    """Partition the coarse hypergraph, project, refine on the original.
    cid=None: flat baseline on the original hypergraph."""
    proj, ref, imb = [], [], []
    for s in range(seeds):
        mtkahypar.set_seed(s)
        ctx = mtk.context_from_preset(mtkahypar.PresetType.DEFAULT)
        ctx.set_partitioning_parameters(k, eps, mtkahypar.Objective.CUT)
        ctx.logging = False
        fine = mtk.create_hypergraph(ctx, n, len(nets), nets)
        if cid is None:
            phg = fine.partition(ctx)
        else:
            nc = int(cid.max()) + 1
            ch = mtk.create_hypergraph(ctx, nc, len(coarse), coarse,
                                       [int(x) for x in np.bincount(cid)], [1] * len(coarse))
            cpart = np.array(ch.partition(ctx).get_partition())
            phg = fine.create_partitioned_hypergraph(ctx, k, cpart[cid].tolist())
        proj.append(phg.cut())
        phg.improve_partition(ctx, 1)
        ref.append(phg.cut())
        imb.append(phg.imbalance(ctx))
    return min(proj), float(np.mean(proj)), min(ref), float(np.mean(ref)), max(imb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hgr"); ap.add_argument("out"); ap.add_argument("walks", nargs="*")
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--cap", type=int, default=16)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--maxcard", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    o = ap.parse_args()

    n, nets = read_hgr(o.hgr)
    target = int(round(n / o.ratio))
    mtk = mtkahypar.initialize(o.threads, False)
    graph = o.hgr.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]

    rows = []
    pm, pa, rm, ra, im = partition(n, nets, None, None, o.k, o.eps, o.seeds, mtk)
    rows.append([graph, "flat", n, 1.0, len(nets), "", pm, f"{pa:.1f}", rm, f"{ra:.1f}", f"{im:.4f}"])
    print(f"{graph}: flat cut min {pm} mean {pa:.1f} | refined min {rm} mean {ra:.1f}", flush=True)

    sources = [("heavy-edge", None)] + [tuple(w.split("=", 1)) for w in o.walks]
    for label, path in sources:
        t0 = time.time()
        a, b, s = heavy_edge_pairs(n, nets, o.maxcard) if path is None else walk_pairs(n, path)
        cid = agglomerate(n, a, b, s, target, o.cap)
        nc, cn, phi, coarse = metrics(n, nets, cid)
        pm, pa, rm, ra, im = partition(n, nets, cid, coarse, o.k, o.eps, o.seeds, mtk)
        rows.append([graph, label, nc, round(n / nc, 3), cn, f"{phi:.4f}",
                     pm, f"{pa:.1f}", rm, f"{ra:.1f}", f"{im:.4f}"])
        print(f"{graph} {label:>14}: |C|={nc} cut_nets={cn} phi={phi:.4f} "
              f"proj min {pm} mean {pa:.1f} | refined min {rm} mean {ra:.1f} "
              f"imb {im:.4f} ({time.time() - t0:.1f}s)", flush=True)

    new = not __import__("os").path.exists(o.out)
    with open(o.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["graph", "score", "clusters", "reduction", "cut_nets",
                        "avg_conductance", "proj_cut_min", "proj_cut_mean",
                        "refined_cut_min", "refined_cut_mean", "max_imbalance"])
        w.writerows(rows)


if __name__ == "__main__":
    main()

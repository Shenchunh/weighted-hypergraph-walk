"""Convert an hMETIS hypergraph to FlowWalker CSR input (star expansion).

Usage: python hgr2flowwalker.py IN.hgr OUT_PREFIX [--alpha A] [--gamma-degree B]
Weights: cell->net s(e) = (|e|-1)^alpha, net->cell gamma_e(u) = d(u)^B (or 1).
Writes OUT_{xadj,edge,weight,label}.bin.
"""
import argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("hgr"); ap.add_argument("out")
ap.add_argument("--alpha", type=float, default=0.0)
ap.add_argument("--gamma-degree", type=float, default=None)
a = ap.parse_args()

with open(a.hgr) as f:
    head = f.readline().split()
    ne, nv = int(head[0]), int(head[1])
    fmt = int(head[2]) if len(head) > 2 else 0
    nets = []
    for _ in range(ne):
        t = [int(x) for x in f.readline().split()]
        if fmt in (1, 11):
            t = t[1:]                       # drop the net weight
        p = sorted(set(x - 1 for x in t))
        if len(p) >= 2:
            nets.append(p)

E = len(nets)
card = np.array([len(p) for p in nets], dtype=np.int64)
pin_net = np.repeat(np.arange(E, dtype=np.int64), card)
pin_v = np.concatenate([np.array(p, dtype=np.int64) for p in nets])
deg = np.bincount(pin_v, minlength=nv)

s = (card - 1).astype(np.float64) ** a.alpha
g = (deg[pin_v].astype(np.float64) ** a.gamma_degree) if a.gamma_degree is not None \
    else np.ones(len(pin_v))

n = nv + E
src = np.concatenate([pin_v, nv + pin_net])          # u -> e, then e -> u
dst = np.concatenate([nv + pin_net, pin_v])
w = np.concatenate([s[pin_net], g]).astype(np.float32)
order = np.lexsort((dst, src))
src, dst, w = src[order], dst[order], w[order]
xadj = np.zeros(n + 1, dtype=np.uint32)
np.cumsum(np.bincount(src, minlength=n), out=xadj[1:])
m = len(dst)

with open(a.out + "_xadj.bin", "wb") as f:
    np.array([n], dtype=np.int32).tofile(f)
    np.array([m], dtype=np.uint32).tofile(f)
    xadj.tofile(f)
dst.astype(np.int32).tofile(a.out + "_edge.bin")
w.tofile(a.out + "_weight.bin")
np.zeros(m, dtype=np.int32).tofile(a.out + "_label.bin")
print(f"{a.hgr}: |V|={nv} nets kept={E} pins={len(pin_v)} -> star graph n={n} m={m}, "
      f"isolated cells={int((deg == 0).sum())}, alpha={a.alpha}, gamma_degree={a.gamma_degree}")

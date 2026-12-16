"""Graph statistics and the share of steps that select a net with |e| > T.

Usage: python scripts/graph_stats.py data/*.hgr
"""
import sys
import numpy as np
T = 256
print("graph,V,E,pins,max_card,max_deg,mean_card,big_nets,pin_share_big,Pbig_a0,Pbig_a1,Pbig_a-1")
for path in sys.argv[1:]:
    with open(path) as f:
        m, n = map(int, f.readline().split()[:2])
        nets = [sorted({int(t) - 1 for t in f.readline().split()}) for _ in range(m)]
    nets = [e for e in nets if len(e) >= 2]
    card = np.array([len(e) for e in nets])
    inc = [[] for _ in range(n)]
    for i, e in enumerate(nets):
        for v in e:
            inc[v].append(i)
    deg = np.array([len(x) for x in inc])
    out = []
    for a in (0.0, 1.0, -1.0):
        s = (card - 1.0) ** a
        big = card > T
        p = [s[x][big[x]].sum() / s[x].sum() for x in inc if x]
        out.append(np.mean(p))
    name = path.replace("\\", "/").split("/")[-1][:-4]
    print(f"{name},{n},{len(nets)},{card.sum()},{card.max()},{deg.max()},{card.mean():.2f},"
          f"{(card > T).sum()},{card[card > T].sum() / card.sum():.3f},"
          + ",".join(f"{x:.4f}" for x in out))

"""Settle one open comparison: in the heavy-tail scenario, is rNB really more powerful
than Linear-INT? 8000 null and 8000 alternative genes."""
import numpy as np, rjnb
from simulate import simulate_celltype

M = {"Linear-INT": rjnb.linear_score, "rNB": lambda *a: rjnb.rnb_score(*a, c=2.0)}

def gene_p(gamma, n, seed0):
    out = {k: [] for k in M}
    for i in range(n):
        d = simulate_celltype(n_donor=300, n_snp=40, gamma=gamma, causal_snp=0,
                              contamination="heavy", seed=seed0 + i)
        a = (d["y"], d["X"], d["offset"], d["G"])
        for k, f in M.items():
            out[k].append(rjnb.acat(f(*a)["p"]))
    return {k: np.array(v) for k, v in out.items()}

N = 8000
null, alt = gene_p(0.0, N, 2_000_000), gene_p(0.20, N, 5_000_000)
res = {}
for k in M:
    thr = float(np.quantile(null[k], 0.05))
    p = float((alt[k] < thr).mean())
    res[k] = (p, np.sqrt(p * (1 - p) / N))
    print(f"{k:12s} type I err {100*float((null[k]<0.05).mean()):5.2f}%   "
          f"fair power {100*p:5.2f}% +/- {100*res[k][1]:.2f}")

d = res["rNB"][0] - res["Linear-INT"][0]
se = np.sqrt(res["rNB"][1] ** 2 + res["Linear-INT"][1] ** 2)
print(f"\ndifference rNB - Linear-INT: {100*d:+.2f} points +/- {100*se:.2f}  "
      f"= {abs(d)/se:.1f} standard errors")
print("verdict:", "real" if abs(d) / se > 2 else "not settled")

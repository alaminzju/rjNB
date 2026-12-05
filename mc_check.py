"""How much of the demo's power table is signal and how much is Monte Carlo noise?
Part 1: repeat the demo's own settings with five independent seed blocks.
Part 2: one large run, enough replicates to rank the methods.
"""
import numpy as np, rjnb
from simulate import simulate_celltype

M = {"Linear-INT": rjnb.linear_score, "NB": rjnb.nb_score,
     "rNB": lambda *a: rjnb.rnb_score(*a, c=2.0)}

def gene_p(sc, gamma, n, seed0):
    out = {k: [] for k in M}
    for i in range(n):
        d = simulate_celltype(n_donor=300, n_snp=40, gamma=gamma, causal_snp=0,
                              contamination=sc, seed=seed0 + i)
        a = (d["y"], d["X"], d["offset"], d["G"])
        for k, f in M.items():
            out[k].append(rjnb.acat(f(*a)["p"]))
    return {k: np.array(v) for k, v in out.items()}

def table(sc, n_null, n_alt, s_null, s_alt, gamma=0.20):
    null, alt = gene_p(sc, 0.0, n_null, s_null), gene_p(sc, gamma, n_alt, s_alt)
    r = {}
    for k in M:
        thr = float(np.quantile(null[k], 0.05))
        r[k] = (100*float((null[k] < 0.05).mean()),
                100*float((alt[k] < 0.05).mean()),
                100*float((alt[k] < thr).mean()))
    return r

print("PART 1  the demo's own settings (400 null, 200 alt genes), five seed blocks")
print("        every number below is produced by exactly the code you ran\n")
for sc in ("clean", "outliers", "heavy"):
    print(f"--- {sc}")
    print(f"{'block':7s} " + "".join(f"{k+' fair':>16s}" for k in M))
    rows = {k: [] for k in M}
    for b in range(5):
        r = table(sc, 400, 200, 10_000 + 7000*b, 90_000 + 7000*b)
        print(f"{b+1:<7d} " + "".join(f"{r[k][2]:15.1f}%" for k in M))
        for k in M:
            rows[k].append(r[k][2])
    print(f"{'spread':7s} " + "".join(f"{max(rows[k])-min(rows[k]):14.1f}pt" for k in M))
    print()

print("\nPART 2  one large run (4000 null, 2000 alt genes) - this is the reliable answer\n")
print(f"{'scenario':10s} {'method':12s} {'type I err':>11s} {'raw power':>10s} {'fair power':>11s} {'+/-':>6s}")
for sc in ("clean", "outliers", "heavy"):
    r = table(sc, 4000, 2000, 300_000, 700_000)
    for k in M:
        t1, raw, fair = r[k]
        se = 100*np.sqrt((fair/100)*(1-fair/100)/2000)
        print(f"{sc if k=='Linear-INT' else '':10s} {k:12s} {t1:10.2f}% {raw:9.1f}% {fair:10.1f}% {se:5.1f}")

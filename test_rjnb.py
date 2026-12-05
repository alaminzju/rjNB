"""Quick checks that rjNB behaves as the manuscript says. Run with: python test_rjnb.py

Each check prints PASS or FAIL and the number it was judged on, so a failure tells you
what went wrong rather than just that something did. Takes under a minute.
"""
import numpy as np

import rjnb
from simulate import simulate_celltype, simulate_multi_celltype

fails = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        fails.append(name)


def null_rate(method, contamination, n_gene=100, n_snp=40, seed0=0):
    ps = []
    for i in range(n_gene):
        d = simulate_celltype(n_donor=300, n_snp=n_snp, gamma=0.0,
                              contamination=contamination, seed=seed0 + i)
        a = (d["y"], d["X"], d["offset"], d["G"])
        ps.append(method(*a)["p"])
    return float(np.mean(np.concatenate(ps) < 0.05))


rnb = lambda *a: rjnb.rnb_score(*a, c=2.0)

# 1. every test is calibrated on clean data
for name, m in [("Linear-INT", rjnb.linear_score), ("NB", rjnb.nb_score), ("rNB", rnb)]:
    r = null_rate(m, "clean")
    check(f"{name} is calibrated on clean data", 0.04 <= r <= 0.06,
          f"type I error {100*r:.2f}% at the 5% level")

# 2. the non-robust test breaks under contamination and the robust one does not
r_nb = null_rate(rjnb.nb_score, "outliers")
r_rnb = null_rate(rnb, "outliers")
check("NB is inflated by outlier donors", r_nb > 0.10, f"type I error {100*r_nb:.2f}%")
check("rNB stays calibrated under outliers", 0.04 <= r_rnb <= 0.07,
      f"type I error {100*r_rnb:.2f}%")

# 3. the scale factor is near one when the model fits
d = simulate_celltype(n_donor=500, n_snp=20, gamma=0.0, contamination="clean", seed=99)
f = rjnb.fit_null(d["y"], d["X"], d["offset"], robust=True, c=2.0)
kappa = (f["a"] ** 2).sum() / f["D"].sum()
check("kappa is near one on clean data", 0.75 <= kappa <= 1.15, f"kappa {kappa:.3f}")

# 4. the dispersion is recovered
check("dispersion is recovered", abs(f["alpha"] - 0.3) < 0.08,
      f"alpha {f['alpha']:.3f} against a true 0.300")

# 5. a real effect is found, at the right variant
d = simulate_celltype(n_donor=300, n_snp=60, gamma=0.4, causal_snp=11,
                      contamination="clean", seed=123)
r = rnb(d["y"], d["X"], d["offset"], d["G"])
check("the causal variant is the lead variant", int(np.argmin(r["p"])) == 11,
      f"lead variant {int(np.argmin(r['p']))}, P {r['p'].min():.3g}")

# 6. ACAT returns a usable P value and is itself calibrated
u = np.random.default_rng(0).uniform(size=(2000, 20))
pa = np.array([rjnb.acat(row) for row in u])
check("ACAT is calibrated on independent uniform P values",
      0.03 <= float(np.mean(pa < 0.05)) <= 0.07,
      f"{100*np.mean(pa < 0.05):.2f}% below 0.05")

# 7. the joint test is calibrated under the null
ps = []
for i in range(60):
    m = simulate_multi_celltype(n_donor=250, n_snp=25, n_celltype=3, gamma=None, seed=700 + i)
    fits, Xs = [], []
    for yk, Xk, ok, keep in zip(m["ys"], m["Xs"], m["offsets"], m["present"]):
        fk = rjnb.fit_null(yk[keep], Xk[keep], ok[keep], robust=True, c=2.0)
        full = {k: np.zeros(len(yk)) for k in ("a", "D")}
        full["a"][keep] = fk["a"]; full["D"][keep] = fk["D"]
        fits.append({**fk, **full}); Xs.append(Xk)
    b, S = rjnb.joint_scores(fits, Xs, m["G"], var="scale")
    ps.append(rjnb.joint_test(b, S)["p"])
r = float(np.mean(np.concatenate(ps) < 0.05))
check("the joint test is calibrated under the null", 0.03 <= r <= 0.08,
      f"type I error {100*r:.2f}%")

# 8. the joint test beats the best single cell type when the effect is shared
win = 0
for i in range(40):
    m = simulate_multi_celltype(n_donor=250, n_snp=25, n_celltype=3,
                                gamma=[0.25, 0.25, 0.25], causal_snp=5, seed=900 + i)
    fits, Xs = [], []
    for yk, Xk, ok, keep in zip(m["ys"], m["Xs"], m["offsets"], m["present"]):
        fk = rjnb.fit_null(yk[keep], Xk[keep], ok[keep], robust=True, c=2.0)
        full = {k: np.zeros(len(yk)) for k in ("a", "D")}
        full["a"][keep] = fk["a"]; full["D"][keep] = fk["D"]
        fits.append({**fk, **full}); Xs.append(Xk)
    b, S = rjnb.joint_scores(fits, Xs, m["G"], var="scale")
    jt = rjnb.joint_test(b, S)
    win += jt["p"][5] < jt["p_ct"][5].min()
check("the joint test beats the best single cell type on shared effects", win >= 24,
      f"{win} of 40 genes")

print("\n" + ("all checks passed" if not fails else "FAILED: " + ", ".join(fails)))
raise SystemExit(1 if fails else 0)

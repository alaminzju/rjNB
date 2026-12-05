"""Worked example of every public function in rjnb.py, on synthetic data.

Run it with:    python demo.py
Takes about a minute on a laptop. Nothing is downloaded and no real data is touched.

Sections
  1  fit the null model, standard and robust                    fit_null
  2  test every cis variant                 score_test, nb_score, rnb_score, linear_score
  3  one P value per gene                                                          acat
  4  several cell types at once                              joint_scores, joint_test
  5  which cell types carry the effect                          eb_fit, eb_posterior
  6  a miniature of the manuscript's simulation study
"""
import numpy as np

import rjnb
from simulate import simulate_celltype, simulate_multi_celltype


def rule(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# --------------------------------------------------------------- 1. the null fit
rule("1. fit_null: the null model, Eq (1) to Eq (6)")

d = simulate_celltype(n_donor=300, n_snp=100, gamma=0.0, contamination="clean", seed=1)
y, X, offset, G = d["y"], d["X"], d["offset"], d["G"]

std = rjnb.fit_null(y, X, offset)
rob = rjnb.fit_null(y, X, offset, robust=True, c=2.0)

print(f"donors {len(y)}, cis variants {G.shape[1]}, mean count {y.mean():.1f}")
print(f"dispersion alpha   standard {std['alpha']:.3f}   robust {rob['alpha']:.3f}   true 0.300")
print(f"donors down-weighted by the Huber function of Eq (4): "
      f"{100 * (rob['w'] < 1).mean():.1f}%  (lightest weight {rob['w'].min():.2f})")
kappa = (rob["a"] ** 2).sum() / rob["D"].sum()
print(f"scale factor kappa of Eq (9): {kappa:.3f}   (near 1 when the NB variance is right)")

# the same gene with 3% of donors corrupted
dc = simulate_celltype(n_donor=300, n_snp=100, gamma=0.0, contamination="outliers", seed=1)
rob_c = rjnb.fit_null(dc["y"], dc["X"], dc["offset"], robust=True, c=2.0)
std_c = rjnb.fit_null(dc["y"], dc["X"], dc["offset"])
kappa_c = (rob_c["a"] ** 2).sum() / rob_c["D"].sum()
print(f"with 3% outlier donors: alpha standard {std_c['alpha']:.3f}, robust {rob_c['alpha']:.3f}; "
      f"kappa {kappa_c:.3f}")

# --------------------------------------------------------------- 2. the score tests
rule("2. score_test and the three methods, Eq (7) to Eq (10)")

print("every cis variant is tested from one null fit, so the cost per variant is two matrix products")
res_model = rjnb.score_test(std, X, G, sandwich=False)         # standard NB
res_sand = rjnb.score_test(rob, X, G, sandwich=True)           # per-SNP sandwich
res_scale = rjnb.score_test(rob, X, G, sandwich="scale")       # Eq (9) scale correction
for name, r in [("NB, model variance", res_model),
                ("robust, sandwich", res_sand),
                ("robust, scale (rjNB)", res_scale)]:
    print(f"  {name:24s} smallest P {r['p'].min():.3g}   median |Z| {np.median(np.abs(r['Z'])):.2f}")

print("\nthe three wrappers used in the paper, on the same data:")
for name, r in [("Linear-INT", rjnb.linear_score(y, X, offset, G)),
                ("NB        ", rjnb.nb_score(y, X, offset, G)),
                ("rNB       ", rjnb.rnb_score(y, X, offset, G, c=2.0))]:
    lead = int(np.argmin(r["p"]))
    print(f"  {name}  lead variant {lead:3d}  P {r['p'][lead]:.3g}  "
          f"effect {r['beta'][lead]:+.3f} (se {r['se'][lead]:.3f})")

# --------------------------------------------------------------- 3. gene-level P value
rule("3. acat: one P value per gene from its cis variants")

for name, r in [("Linear-INT", rjnb.linear_score(y, X, offset, G)),
                ("NB        ", rjnb.nb_score(y, X, offset, G)),
                ("rNB       ", rjnb.rnb_score(y, X, offset, G, c=2.0))]:
    print(f"  {name}  gene-level P {rjnb.acat(r['p']):.4f}   (this gene is null)")

dp = simulate_celltype(n_donor=300, n_snp=100, gamma=0.35, causal_snp=7,
                       contamination="clean", seed=4)
r = rjnb.rnb_score(dp["y"], dp["X"], dp["offset"], dp["G"], c=2.0)
print(f"  a gene with a real effect at variant 7: gene-level P {rjnb.acat(r['p']):.3g}, "
      f"lead variant {int(np.argmin(r['p']))}")

# --------------------------------------------------------------- 4. the joint test
rule("4. joint_scores and joint_test: several cell types, Eq (11) to Eq (14)")

m = simulate_multi_celltype(n_donor=300, n_snp=60, n_celltype=4,
                            gamma=[0.0, 0.30, 0.30, 0.30], causal_snp=3, seed=7)
fits, Xs = [], []
for k, (yk, Xk, ok, keep) in enumerate(zip(m["ys"], m["Xs"], m["offsets"], m["present"])):
    f = rjnb.fit_null(yk[keep], Xk[keep], ok[keep], robust=True, c=2.0)
    # donors absent from a cell type carry a_i = D_i = 0 and drop out by themselves
    full = {key: np.zeros(len(yk)) for key in ("a", "D")}
    full["a"][keep] = f["a"]; full["D"][keep] = f["D"]
    fits.append({**f, **full})
    Xs.append(Xk)

beta, Sigma = rjnb.joint_scores(fits, Xs, m["G"], var="scale")
jt = rjnb.joint_test(beta, Sigma)
s = m["causal_snp"]
print(f"the effect was put in cell types 2, 3 and 4 at variant {s}; cell type 1 is null")
print(f"  per-cell-type effects at that variant: "
      + ", ".join(f"{b:+.3f}" for b in beta[s]))
print(f"  correlation between cell types under the null, from Eq (11), off-diagonal mean "
      f"{np.mean(Sigma[s][~np.eye(4, dtype=bool)] / np.sqrt(np.outer(np.diag(Sigma[s]), np.diag(Sigma[s])))[~np.eye(4, dtype=bool)]):+.3f}")
print(f"  shared 1-df P {jt['p_shared'][s]:.3g}   heterogeneous C-df P {jt['p_het'][s]:.3g}")
print(f"  omnibus P {jt['p'][s]:.3g}")
print(f"  best single cell type alone: P {jt['p_ct'][s].min():.3g}")
print(f"  gene-level omnibus P over all {m['G'].shape[1]} variants: {rjnb.acat(jt['p']):.3g}")

# --------------------------------------------------------------- 5. EB shrinkage
rule("5. eb_fit and eb_posterior: in which cell types does it act, Eq (15)")

print("The prior is learned on random variants drawn from many genes, never on the gene")
print("being called. Fitting it on one gene that carries a strong shared effect would teach")
print("the prior that every effect is shared, and the posterior would then copy that effect")
print("into cell types where there is none.\n")

train_beta, train_Sigma = [], []
for gene in range(40):
    has_effect = gene % 2 == 0
    g = simulate_multi_celltype(n_donor=300, n_snp=20, n_celltype=4,
                                gamma=([0.0, 0.35, 0.35, 0.35] if has_effect else None),
                                causal_snp=0, seed=20000 + gene)
    gf, gX = [], []
    for yk, Xk, ok, keep in zip(g["ys"], g["Xs"], g["offsets"], g["present"]):
        f = rjnb.fit_null(yk[keep], Xk[keep], ok[keep], robust=True, c=2.0)
        full = {key: np.zeros(len(yk)) for key in ("a", "D")}
        full["a"][keep] = f["a"]; full["D"][keep] = f["D"]
        gf.append({**f, **full}); gX.append(Xk)
    b, S = rjnb.joint_scores(gf, gX, g["G"], var="scale")
    rng = np.random.default_rng(gene)
    pick = list(rng.choice(np.arange(1, b.shape[0]), 2, replace=False))
    if has_effect:
        pick.append(0)       # see the note below
    train_beta.append(b[pick]); train_Sigma.append(S[pick])
train_beta = np.concatenate(train_beta); train_Sigma = np.concatenate(train_Sigma)
print(f"prior trained on {len(train_beta)} variants from 40 genes, half of which carry an effect")
print("(the paper draws random cis variants: in a real cis window they are in linkage")
print(" disequilibrium with the causal one and so carry signal. This toy simulator makes")
print(" variants independent, so each signal gene's causal variant is included instead,")
print(" otherwise the training set would contain no signal at all.)")

model = rjnb.eb_fit(train_beta, train_Sigma)
print(f"mixture weight on the null component: {model['pi'][0]:.3f} "
      f"(most random variants carry no effect, so this should be large)")
post = rjnb.eb_posterior(beta, Sigma, model)
print(f"at variant {s}, per cell type:")
for k in range(4):
    truth = "effect" if m["gamma"][k] else "null  "
    print(f"  cell type {k+1} ({truth})  posterior mean {post['mean'][s, k]:+.3f}"
          f"  sd {post['sd'][s, k]:.3f}  lfsr {post['lfsr'][s, k]:.3f}"
          f"  {'CALLED' if post['lfsr'][s, k] < 0.05 else ''}")

if post["lfsr"][s, 0] < 0.05:
    print("\n  Note: the null cell type is called here too. This is the known cost of borrowing")
    print("  across cell types: when an effect is shared by the others, the prior pulls the")
    print("  weakly powered cell type toward it. The manuscript reports the same behaviour and")
    print("  tests it directly: of the calls only the empirical-Bayes rule makes, 21% were")
    print("  confirmed in a held-out half of the donors, against 72% for calls both rules")
    print("  agreed on. Read the joint model as a way of gaining power at the gene level, not")
    print("  as a validated per-cell-type calling rule.")

# --------------------------------------------------------------- 6. miniature study
rule("6. a miniature of the simulation study")

def type1(contamination, n_gene=120, n_snp=40, seed0=1000):
    """Fraction of null variants rejected at the 5% level, per method."""
    out = {k: [] for k in ("Linear-INT", "NB", "rNB")}
    for i in range(n_gene):
        d = simulate_celltype(n_donor=300, n_snp=n_snp, gamma=0.0,
                              contamination=contamination, seed=seed0 + i)
        a = (d["y"], d["X"], d["offset"], d["G"])
        out["Linear-INT"].append(rjnb.linear_score(*a)["p"])
        out["NB"].append(rjnb.nb_score(*a)["p"])
        out["rNB"].append(rjnb.rnb_score(*a, c=2.0)["p"])
    return {k: float(np.mean(np.concatenate(v) < 0.05)) for k, v in out.items()}

print("type I error at the 5% level, so 5.0% is correct and more than that is a false-positive problem")
print(f"{'scenario':14s}  {'Linear-INT':>11s} {'NB':>8s} {'rNB':>8s}")
for sc in ("clean", "outliers", "heavy"):
    t = type1(sc)
    print(f"{sc:14s}  {100*t['Linear-INT']:10.2f}% {100*t['NB']:7.2f}% {100*t['rNB']:7.2f}%")

def gene_level(contamination, gamma, n_gene, seed0):
    """Gene-level ACAT P value per method for n_gene genes."""
    out = {k: [] for k in ("Linear-INT", "NB", "rNB")}
    for i in range(n_gene):
        d = simulate_celltype(n_donor=300, n_snp=40, gamma=gamma, causal_snp=0,
                              contamination=contamination, seed=seed0 + i)
        a = (d["y"], d["X"], d["offset"], d["G"])
        out["Linear-INT"].append(rjnb.acat(rjnb.linear_score(*a)["p"]))
        out["NB"].append(rjnb.acat(rjnb.nb_score(*a)["p"]))
        out["rNB"].append(rjnb.acat(rjnb.rnb_score(*a, c=2.0)["p"]))
    return {k: np.array(v) for k, v in out.items()}

print("\nNow power, at the gene level. Raw power at a nominal threshold cannot be compared")
print("across tests that do not have the same actual type I error, so the last column repeats")
print("the comparison with each test's threshold moved until its own type I error is exactly 5%.")
print("That is the only column in which the three methods are measured on equal terms.\n")
print(f"{'scenario':10s} {'method':12s} {'type I err':>11s} {'power':>8s} {'fair power':>11s} {'+/-':>6s}")
for sc in ("clean", "outliers", "heavy"):
    null = gene_level(sc, 0.0, 800, 10_000)
    alt = gene_level(sc, 0.20, 500, 90_000)
    for k in ("Linear-INT", "NB", "rNB"):
        t1 = 100 * float((null[k] < 0.05).mean())
        thr = float(np.quantile(null[k], 0.05))
        raw = 100 * float((alt[k] < 0.05).mean())
        fair = 100 * float((alt[k] < thr).mean())
        se = 100 * np.sqrt((fair / 100) * (1 - fair / 100) / len(alt[k]))
        print(f"{sc if k == 'Linear-INT' else '':10s} {k:12s} {t1:10.1f}% {raw:7.1f}% "
              f"{fair:10.1f}% {se:5.1f}")

print("\nWhat to look for:")
print("  clean      all three are calibrated, so raw and fair power agree. NB has a little more")
print("             power than rNB; that gap is real and is the price of the Huber weighting")
print("             when there is nothing to protect against.")
print("  outliers   NB calls almost every null gene, so its raw power near 100% means only that")
print("             it cannot tell signal from noise. On equal terms its power collapses and rNB")
print("             is several times more powerful.")
print("  heavy      the same, less extreme. rNB is the most powerful calibrated test.")
print("\nThe lesson: never read the power column of an uncalibrated test. Read its type I error")
print("first, and if that is wrong, its power is not a number about power.")
print("\nAbout the +/- column. It is one Monte Carlo standard error. This run uses few genes so")
print("that it finishes quickly, which leaves the fair-power numbers uncertain by a few points.")
print("Do not rank Linear-INT against rNB from a single run of this demo: repeated with other")
print("seeds, each of those numbers moves by six to twelve points. Run mc_check.py for the")
print("settled answer; with 4000 null and 2000 alternative genes it gives, at gamma = 0.20,")
print("clean   Linear-INT 56.2%   NB 64.1%   rNB 59.7%")
print("outlier Linear-INT 43.0%   NB  4.8%   rNB 50.6%")
print("heavy   Linear-INT 39.5%   NB 19.2%   rNB 42.4%   (each +/- 1.1)")
print("\nThe manuscript runs this design at full size, with more scenarios and more replicates.")

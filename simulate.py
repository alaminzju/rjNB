"""Synthetic pseudobulk sc-eQTL data for rjNB.

No real data is used anywhere. Everything here is generated from a seed, so every
run is reproducible and anyone can run the demo without downloading a cohort.

The generator mirrors the simulation design of the manuscript at a small scale:

  counts        y_ik ~ NB(mu_ik, alpha_k),  log mu_ik = x_i' b_k + g_i gamma_k + log L_ik
  library size  log L_ik drawn per donor, so donors differ in depth as they do in real data
  covariates    an intercept, sex, age and two genotype principal components
  genotypes     biallelic, Hardy-Weinberg, minor allele frequency drawn per variant

Three contamination settings, the same three the manuscript uses:

  "clean"       the NB model is correct
  "outliers"    a small fraction of donors have their count multiplied by a large factor
  "heavy"       the donor-level random effect has a heavy tail (Student t, clipped, rather
                than normal)
"""
import numpy as np

__all__ = ["simulate_celltype", "simulate_multi_celltype", "make_covariates", "make_genotypes"]


def make_covariates(n, rng):
    """Intercept, sex, age and two genotype principal components. Returns (n, 5)."""
    sex = rng.integers(0, 2, n).astype(float)
    age = (rng.normal(55, 15, n) - 55) / 15.0
    pc = rng.normal(0, 1, (n, 2)) * 0.05
    return np.column_stack([np.ones(n), sex, age, pc])


def make_genotypes(n, n_snp, rng, maf_range=(0.05, 0.5)):
    """Biallelic dosages 0/1/2 under Hardy-Weinberg. Returns (n, n_snp) float."""
    maf = rng.uniform(*maf_range, n_snp)
    return rng.binomial(2, maf[None, :], size=(n, n_snp)).astype(float)


def simulate_celltype(n_donor=300, n_snp=100, alpha=0.3, mean_count=20.0,
                      gamma=0.0, causal_snp=0, contamination="clean",
                      frac_outlier=0.03, outlier_factor=25.0, t_df=3.0,
                      seed=0, X=None, G=None):
    """One gene in one cell type.

    gamma       allelic effect on the log scale; 0 gives data under the null
    causal_snp  which column of G carries that effect
    returns     dict with y, X, offset, G, ncell and the settings used
    """
    rng = np.random.default_rng(seed)
    if X is None:
        X = make_covariates(n_donor, rng)
    if G is None:
        G = make_genotypes(n_donor, n_snp, rng)

    ncell = rng.lognormal(np.log(80), 0.8, n_donor).clip(5, 5000)
    offset = np.log(ncell * 1200.0)                      # library size grows with cell number
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(mean_count) - np.log(1200.0 * 80.0)
    beta[1:] = rng.normal(0, 0.05, X.shape[1] - 1)

    eta = X @ beta + offset
    if contamination == "heavy":
        # Student t is unbounded: one draw in a million exceeds 100, which would put a
        # donor's expected count past 10^17 and break the NB generator. Clipping at 12
        # keeps the tail heavy (a 25-fold multiplier on the mean) and keeps it finite.
        # This affects about one donor in a thousand.
        eta = eta + np.clip(rng.standard_t(t_df, n_donor), -12.0, 12.0) * 0.25
    if gamma:
        eta = eta + gamma * G[:, causal_snp]

    mu = np.minimum(np.exp(eta), 1e9)      # guard, far above any realistic pseudobulk count
    y = rng.negative_binomial(1.0 / alpha, 1.0 / (1.0 + alpha * mu)).astype(float)

    if contamination == "outliers":
        k = max(1, int(round(frac_outlier * n_donor)))
        hit = rng.choice(n_donor, k, replace=False)
        y[hit] = y[hit] * outlier_factor + rng.integers(0, 50, k)

    return dict(y=y, X=X, offset=offset, G=G, ncell=ncell,
                alpha=alpha, gamma=gamma, causal_snp=causal_snp,
                contamination=contamination, seed=seed)


def simulate_multi_celltype(n_donor=300, n_snp=60, n_celltype=4, gamma=None,
                            causal_snp=0, mean_counts=None, alpha=0.3,
                            contamination="clean", missing_frac=None, seed=0):
    """The same gene in several cell types of one cohort.

    Donors are shared across cell types, which is what makes the estimates correlated
    under the null and is the reason Eq (11) estimates that correlation.

    gamma          per-cell-type effect, length n_celltype; None means all null
    mean_counts    per-cell-type mean count; defaults to a range from abundant to rare
    missing_frac   per-cell-type fraction of donors with no cells of that type;
                   defaults to 0 for the first type and rising for the rarer ones
    returns        dict with ys, Xs, offsets, G and the per-cell-type settings
    """
    rng = np.random.default_rng(seed)
    X = make_covariates(n_donor, rng)
    G = make_genotypes(n_donor, n_snp, rng)
    if gamma is None:
        gamma = np.zeros(n_celltype)
    gamma = np.asarray(gamma, float)
    if mean_counts is None:
        mean_counts = np.geomspace(40, 2.0, n_celltype)
    if missing_frac is None:
        missing_frac = np.linspace(0.0, 0.25, n_celltype)

    ys, Xs, offsets, present = [], [], [], []
    for k in range(n_celltype):
        d = simulate_celltype(n_donor=n_donor, n_snp=n_snp, alpha=alpha,
                              mean_count=mean_counts[k], gamma=gamma[k],
                              causal_snp=causal_snp, contamination=contamination,
                              seed=int(rng.integers(0, 2**31)), X=X, G=G)
        keep = np.ones(n_donor, bool)
        m = int(round(missing_frac[k] * n_donor))
        if m:
            keep[rng.choice(n_donor, m, replace=False)] = False
        ys.append(d["y"]); offsets.append(d["offset"]); Xs.append(X); present.append(keep)

    return dict(ys=ys, Xs=Xs, offsets=offsets, G=G, present=present,
                gamma=gamma, mean_counts=np.asarray(mean_counts),
                causal_snp=causal_snp, contamination=contamination, seed=seed)

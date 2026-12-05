"""rjNB: robust, joint multi-cell-type negative binomial score tests for pseudobulk sc-eQTL mapping.

Part A  robust weighted NB score test for one cell type
Part B  joint test and empirical-Bayes shrinkage across cell types
Also: reference implementations of the standard NB score test (jaxQTL-negbinom style)
and the linear rank-inverse-normal model (tensorQTL style).

This module contains no data and reads no files. Everything it needs is passed in as
arrays. See simulate.py for synthetic data and demo.py for a worked example of every
function.

Where the manuscript's equations live in this file
--------------------------------------------------
Eq (1)  NB mean model, log mu = X b + g gamma + log L      fit_null, the exp(X @ b + offset) lines
Eq (2)  variance V = mu + alpha mu^2                       fit_null, the V = mu + alpha * mu ** 2 lines
Eq (3)  Huber-weighted mean estimating equation            fit_null, the IRLS loop when robust=True
Eq (4)  Huber psi and the weights w_i                      huber_w
Eq (5)  weighted-likelihood dispersion update              fit_null, the optimize call on w * _nb_ll
Eq (6)  per-donor score a_i and working weight D_i         fit_null, the returned "a" and "D"
Eq (7)  genotype residualized on covariates in the D metric  score_test, Ghat
Eq (8)  score U and model information J                    score_test, U and J
Eq (9)  scale factor kappa = sum a_i^2 / sum D_i           score_test, sandwich="scale"
Eq (10) Z, gamma hat and its standard error                score_test, the returned Z, beta, se
Eq (11) between-cell-type correlation R from a_ik          joint_scores, R
Eq (12) joint covariance Sigma of the C estimates          joint_scores, Sigma
Eq (13) shared-effect 1-df statistic                       joint_test, T_sh
Eq (14) heterogeneous C-df statistic                       joint_test, T_het
Eq (15) mash-style mixture prior over sharing patterns     eb_fit, eb_posterior
        Cauchy combination of dependent P values           acat

Note on Eq (3). The weighting is the Mallows-type form: the Huber function is applied to
the Pearson residual and no Fisher-consistency term is subtracted. The fully
Fisher-consistent estimator of Cantoni and Ronchetti subtracts E{psi_c(r_i)} here and
replaces w_i in Eq (6) by E{psi_c(r_i) r_i}, both under the NB probability mass function.
Those expectations are deliberately not computed. The scale factor of Eq (9) absorbs the
resulting small bias, and calibration is established empirically in the simulations.
"""
import numpy as np
from scipy import stats, optimize
from scipy.special import gammaln


# ----------------------------------------------------------------------------- helpers
def _nb_ll(y, mu, alpha):
    """NB2 log-likelihood per observation; alpha may be a vector."""
    alpha = np.maximum(alpha, 1e-8)
    r = 1.0 / alpha
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def _wls(X, w, z):
    XtW = X.T * w
    return np.linalg.solve(XtW @ X + 1e-10 * np.eye(X.shape[1]), XtW @ z)


def huber_w(r, c):
    """Huber weight of Eq (4): w_i = min(1, c/|r_i|)."""
    a = np.abs(r)
    return np.where(a <= c, 1.0, c / np.maximum(a, 1e-12))


# ----------------------------------------------------------------------------- null model
def fit_null(y, X, offset, ncell=None, robust=False, c=2.0, n_outer=12):
    """Fit the NB null model  log mu = X b + offset,  Var = mu + alpha_i mu^2.

    alpha_i = a0                 (standard)
    alpha_i = a0 + a1 / ncell_i  (cell-count-aware dispersion; when ncell is given)
    robust=True: Huber weights on Pearson residuals in both the mean and the
    dispersion estimating equations.
    """
    n = len(y)
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.sum(), 0.5) / np.exp(offset).sum())
    for _ in range(8):                               # Poisson start
        mu = np.exp(np.clip(X @ b + offset, -700, 300))
        b = _wls(X, mu, X @ b + (y - mu) / mu)
    mu = np.exp(np.clip(X @ b + offset, -700, 300))
    a0 = max((((y - mu) ** 2 - mu) / mu ** 2).mean(), 1e-3)
    par = np.array([a0, 0.0])
    inv_n = None if ncell is None else 1.0 / np.maximum(ncell, 1.0)
    w = np.ones(n)
    for _ in range(n_outer):
        alpha = par[0] + (0.0 if inv_n is None else par[1] * inv_n)
        for _ in range(4):                           # IRLS for the mean
            mu = np.clip(np.exp(np.clip(X @ b + offset, -700, 300)), 1e-10, 1e12)
            V = mu + alpha * mu ** 2
            if robust:
                # Eq (4): weights from the Pearson residual of Eq (2)
                w = huber_w((y - mu) / np.sqrt(V), c)
            b_new = _wls(X, w * mu ** 2 / V, X @ b + (y - mu) / mu)
            step = np.max(np.abs(b_new - b))
            b = b_new
            if step < 1e-8:
                break
        mu = np.clip(np.exp(np.clip(X @ b + offset, -700, 300)), 1e-10, 1e12)

        if inv_n is None:                            # Eq (5): dispersion by weighted ML
            f = lambda la: -np.sum(w * _nb_ll(y, mu, np.exp(la)))
            res = optimize.minimize_scalar(f, bounds=(-12, 4), method="bounded")
            new = np.array([np.exp(res.x), 0.0])
        else:
            f = lambda p: -np.sum(w * _nb_ll(y, mu, np.exp(p[0]) + np.exp(p[1]) * inv_n))
            res = optimize.minimize(f, np.log(np.maximum([par[0], max(par[1], 1e-3)], 1e-6)),
                                    method="L-BFGS-B", bounds=[(-12, 4), (-12, 8)])
            new = np.exp(res.x)
        done = np.max(np.abs(new - par) / (par + 1e-6)) < 1e-4
        par = new
        if done:
            break
    alpha = par[0] + (0.0 if inv_n is None else par[1] * inv_n)
    mu = np.clip(np.exp(np.clip(X @ b + offset, -700, 300)), 1e-10, 1e12)
    V = mu + alpha * mu ** 2
    r = (y - mu) / np.sqrt(V)
    w = huber_w(r, c) if robust else np.ones(n)
    return dict(beta=b, mu=mu, alpha=alpha, par=par, V=V, pearson=r, w=w,
                D=w * mu ** 2 / V,                    # Eq (6): working weight D_i
                a=w * (y - mu) * mu / V)              # Eq (6): score contribution a_i


# ----------------------------------------------------------------------------- score tests
def score_test(fit, X, G, sandwich=False, return_parts=False):
    """Block score test of every column of G (n x p) given a fitted null model.

    sandwich=False   : model-based variance  J = sum_i ghat_i^2 D_i   (standard NB score test)
    sandwich=True    : empirical variance    sum_i ghat_i^2 a_i^2
    sandwich="scale" : kappa * J with kappa = sum_i a_i^2 / sum_i D_i  (robust scale correction)
    """
    D, a = fit["D"], fit["a"]
    XtD = X.T * D
    Ghat = G - X @ np.linalg.solve(XtD @ X + 1e-10 * np.eye(X.shape[1]), XtD @ G)  # Eq (7)
    U = Ghat.T @ a                                    # Eq (8): score
    J = (Ghat ** 2).T @ D                             # Eq (8): model information
    if sandwich == "scale":
        var = J * (a ** 2).sum() / D.sum()         # Eq (9): kappa times J
    elif sandwich:
        var = (Ghat ** 2).T @ (a ** 2)
    else:
        var = J
    var = np.maximum(var, 1e-300)
    Z = U / np.sqrt(var)
    # Eq (10): the statistic, the effect estimate and its standard error
    out = dict(Z=Z, p=2 * stats.norm.sf(np.abs(Z)), beta=U / J, se=np.sqrt(var) / J)
    if return_parts:
        out["Ghat"], out["J"] = Ghat, J
    return out


def nb_score(y, X, offset, G):
    """Standard pseudobulk NB score test (jaxQTL-negbinom style)."""
    return score_test(fit_null(y, X, offset), X, G, sandwich=False)


def rnb_score(y, X, offset, G, ncell=None, c=2.0, var="scale"):
    """Proposed robust weighted NB score test (Part A)."""
    return score_test(fit_null(y, X, offset, ncell=ncell, robust=True, c=c), X, G, sandwich=var)


def int_transform(v):
    r = stats.rankdata(v, method="average")
    return stats.norm.ppf((r - 0.5) / len(v))


def linear_score(y, X, offset, G):
    """Linear model on rank-inverse-normal-transformed library-normalised counts (tensorQTL style)."""
    t = int_transform(y / np.exp(offset))
    Q, _ = np.linalg.qr(X)
    tr = t - Q @ (Q.T @ t)
    Gr = G - Q @ (Q.T @ G)
    df = len(y) - X.shape[1] - 1
    gg = np.maximum((Gr ** 2).sum(0), 1e-300)
    b = Gr.T @ tr / gg
    rss = (tr ** 2).sum() - b ** 2 * gg
    se = np.sqrt(np.maximum(rss, 1e-300) / df / gg)
    T = b / se
    return dict(Z=T, p=2 * stats.t.sf(np.abs(T), df), beta=b, se=se)


# ----------------------------------------------------------------------------- p-value combination
def acat(p, w=None, axis=0):
    """Cauchy combination of p-values."""
    p = np.clip(np.asarray(p, float), 1e-300, 1 - 1e-15)
    w = np.full(p.shape[axis], 1.0 / p.shape[axis]) if w is None else np.asarray(w, float) / np.sum(w)
    shape = [1] * p.ndim
    shape[axis] = -1
    t = np.where(p < 1e-15, 1.0 / (p * np.pi), np.tan((0.5 - p) * np.pi))
    T = (w.reshape(shape) * t).sum(axis)
    return np.where(T > 1e15, 1.0 / (T * np.pi), stats.cauchy.sf(T))


# ----------------------------------------------------------------------------- Part B: joint test
def joint_scores(fits, Xs, G, var="scale"):
    """Per-cell-type one-step effects and their joint null covariance for every SNP.

    fits: list of C null fits, each with full-length (n donors) a and D vectors;
          donors absent from a cell type carry a_i = D_i = 0 and drop out by themselves.
    Xs:   the covariate matrix used for each cell type (they differ: expression PCs
          are computed per cell type).
    Returns beta (p x C) and Sigma (p x C x C).
    """
    C, p = len(fits), G.shape[1]
    U = np.empty((C, p)); J = np.empty((C, p)); V = np.empty((C, p))
    for k, (f, X) in enumerate(zip(fits, Xs)):
        s = score_test(f, X, G, sandwich=var, return_parts=True)
        J[k] = s["J"]; U[k] = s["beta"] * s["J"]; V[k] = (s["se"] * s["J"]) ** 2
    A = np.column_stack([f["a"] for f in fits])
    R = A.T @ A                                           # Eq (11): from the a_ik of Eq (6)
    d = np.sqrt(np.maximum(np.diag(R), 1e-300))
    R = R / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    sd = np.sqrt(np.maximum(V, 1e-300)).T                 # p x C, sd of the score U
    S = sd[:, :, None] * sd[:, None, :] * R[None]         # cov of U
    Jt = np.maximum(J, 1e-300).T
    beta = (U.T / Jt)
    Sigma = S / (Jt[:, :, None] * Jt[:, None, :])         # Eq (12): cov of gamma hat
    return beta, Sigma


def joint_test(beta, Sigma):
    """Omnibus test of 'eQTL in at least one cell type'.

    Combines (i) a shared-effect 1-df test, (ii) a heterogeneous C-df test and
    (iii) the C single-cell-type tests with the Cauchy combination.
    """
    p_, C = beta.shape
    Si = np.linalg.inv(Sigma + 1e-12 * np.eye(C))
    one = np.ones(C)
    num = np.einsum("k,pkl,pl->p", one, Si, beta)
    den = np.einsum("k,pkl,l->p", one, Si, one)
    T_sh = num ** 2 / den                                 # Eq (13)
    T_het = np.einsum("pk,pkl,pl->p", beta, Si, beta)     # Eq (14)
    z = beta / np.sqrt(np.einsum("pkk->pk", Sigma))
    p_sh = stats.chi2.sf(T_sh, 1)
    p_het = stats.chi2.sf(T_het, C)
    p_ct = 2 * stats.norm.sf(np.abs(z))
    allp = np.column_stack([p_sh, p_het, p_ct])
    w = np.r_[1 / 3, 1 / 3, np.full(C, 1 / (3 * C))]
    return dict(p=acat(allp, w, axis=1), p_shared=p_sh, p_het=p_het, p_ct=p_ct,
                beta_shared=num / den, se_shared=1 / np.sqrt(den))


# ----------------------------------------------------------------------------- Part B: EB shrinkage
def _mvn_logpdf(b, cov):
    L = np.linalg.cholesky(cov)
    sol = np.linalg.solve(L, b[..., None])[..., 0]
    return -0.5 * (sol ** 2).sum(-1) - np.log(np.einsum("...kk->...k", L)).sum(-1) - 0.5 * b.shape[-1] * np.log(2 * np.pi)


def eb_patterns(C):
    pats = [np.eye(C), np.ones((C, C)), 0.5 * np.eye(C) + 0.5 * np.ones((C, C))]
    for k in range(C):
        e = np.zeros((C, C)); e[k, k] = 1.0; pats.append(e)
    return pats


def eb_fit(beta, Sigma, scales=(0.02, 0.05, 0.1, 0.2, 0.4), n_iter=200):
    """Eq (15): fit the mixture weights of the mash-style prior by EM."""
    C = beta.shape[1]
    comps = [np.zeros((C, C))] + [s ** 2 * U for U in eb_patterns(C) for s in scales]
    L = np.column_stack([_mvn_logpdf(beta, Sigma + U[None]) for U in comps])
    L -= L.max(1, keepdims=True)
    lik = np.exp(L)
    pi = np.full(len(comps), 1.0 / len(comps))
    prior = np.ones(len(comps)); prior[0] = 10.0     # mild null-favouring penalty as in mash
    for _ in range(n_iter):
        post = lik * pi
        post /= post.sum(1, keepdims=True)
        pi = (post.sum(0) + prior - 1) / (len(beta) + (prior - 1).sum())
    return dict(pi=pi, comps=comps)


def eb_posterior(beta, Sigma, model):
    """Posterior mean, sd and local false sign rate for each cell type."""
    comps, pi = model["comps"], model["pi"]
    n, C = beta.shape
    logw = np.column_stack([_mvn_logpdf(beta, Sigma + U[None]) for U in comps]) + np.log(pi + 1e-300)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw); w /= w.sum(1, keepdims=True)
    Si = np.linalg.inv(Sigma + 1e-12 * np.eye(C))
    pm = np.zeros((n, C)); neg = np.zeros((n, C)); zero = np.zeros((n, C)); m2 = np.zeros((n, C))
    for k, U in enumerate(comps):
        if not U.any():
            zero += w[:, [k]]
            continue
        # posterior cov = U - U (U + Sigma)^-1 U ; mean = U (U + Sigma)^-1 b
        A = U[None] @ np.linalg.inv(Sigma + U[None])
        mk = np.einsum("pkl,pl->pk", A, beta)
        vk = np.maximum(np.einsum("kk->k", U)[None] - np.einsum("pkl,lk->pk", A, U), 0)
        sd = np.sqrt(vk)
        point = sd < 1e-10                             # coordinates with no prior mass
        ng = np.where(point, 0.0, stats.norm.cdf(0, mk, np.where(point, 1, sd)))
        zero += w[:, [k]] * point
        neg += w[:, [k]] * ng * (~point)
        pm += w[:, [k]] * mk
        m2 += w[:, [k]] * (mk ** 2 + vk)
    pos = 1 - neg - zero
    lfsr = np.minimum(neg + zero, pos + zero)
    return dict(mean=pm, sd=np.sqrt(np.maximum(m2 - pm ** 2, 0)), lfsr=np.clip(lfsr, 0, 1))

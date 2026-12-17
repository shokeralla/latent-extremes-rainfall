"""Tail triple collocation utilities (Python version used for the application).

Estimation follows the simulation engine sim/ttcsim.c:
 * chi_kl(u): pooled over sites, exceedance of the within-site empirical u-quantile
   (recomputed in every bootstrap sample, so marginal uncertainty is included);
 * d_kl = {2 Phi^{-1}(1 - chi/2)}^2, with chi floored at 0.5/(n_exc+1);
 * v >= 0 by GLS with a season-block bootstrap covariance (active-set enumeration);
 * J with a recentred bootstrap p-value (Hall and Horowitz, 1996) and, for reference,
   the chi^2_q p-value with q = K(K-3)/2.
"""
import itertools
import numpy as np
from scipy.stats import norm, chi2


def pairs(K):
    return list(itertools.combinations(range(K), 2))


def design(K):
    P = pairs(K)
    A = np.zeros((len(P), K))
    for r, (k, l) in enumerate(P):
        A[r, k] = A[r, l] = 1.0
    return A


def exceed_counts(X, u):
    """X: (n, K) data of one site. Returns (marginal counts, joint counts) per pair."""
    n, K = X.shape
    q = np.sort(X, axis=0)[int(np.ceil(u * n)) - 1]
    E = X > q
    P = pairs(K)
    mk = np.array([E[:, k].sum() for k, l in P])
    jk = np.array([(E[:, k] & E[:, l]).sum() for k, l in P])
    return mk, jk


def chi_from_counts(mk, jk, floor=0.5):
    chi = np.where(mk > 0, jk / np.maximum(mk, 1), 0.0)
    fl = floor / (mk + 1.0)
    return np.clip(chi, fl, 1 - fl)


def d_from_chi(chi):
    return (2 * norm.ppf(1 - chi / 2)) ** 2


def nngls(d, Wi, A):
    K = A.shape[1]
    best, vb = np.inf, np.zeros(K)
    for m in range(K + 1):
        for S in itertools.combinations(range(K), m):
            v = np.zeros(K)
            if m:
                As = A[:, S]
                M = As.T @ Wi @ As
                try:
                    vs = np.linalg.solve(M, As.T @ Wi @ d)
                except np.linalg.LinAlgError:
                    continue
                if np.any(vs < 0):
                    continue
                v[list(S)] = vs
            r = d - A @ v
            obj = r @ Wi @ r
            if obj < best:
                best, vb = obj, v
    return vb, best


def ttc_fit(d, D_boot, weights='gls'):
    """d: point estimate (P,), D_boot: (B, P) bootstrap replicates of d."""
    P = len(d)
    K = int(round((1 + np.sqrt(1 + 8 * P)) / 2))
    A = design(K)
    Om = np.cov(D_boot, rowvar=False) + 1e-9 * np.eye(P)
    Wi = np.linalg.inv(Om) if weights == 'gls' else np.eye(P)
    v, J = nngls(d, Wi, A)
    Av = A @ v
    S, Jc = [], []
    for db in D_boot:
        vb, _ = nngls(db, Wi, A)
        S.append(np.sqrt(vb))
        _, jc = nngls(db - d + Av, Wi, A)
        Jc.append(jc)
    S, Jc = np.array(S), np.array(Jc)
    q = K * (K - 3) // 2
    return dict(sigma=np.sqrt(v), lo=np.percentile(S, 2.5, axis=0), hi=np.percentile(S, 97.5, axis=0),
                J=J, df=q, p_boot=(1 + np.sum(Jc >= J)) / (len(Jc) + 1),
                p_chi2=(1 - chi2.cdf(J, q)) if q > 0 else np.nan, cond_Omega=float(np.linalg.cond(Om)))

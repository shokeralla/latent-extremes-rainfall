"""Unit tests for the estimation code (run: python tests/test_core.py)."""
import os, sys
import numpy as np
from scipy.optimize import lsq_linear
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
from ttc_lib import design, nngls, exceed_counts, chi_from_counts, d_from_chi, ttc_fit, pairs

rng = np.random.default_rng(1)

def test_nngls_matches_bvls():
    A = design(4)
    for _ in range(500):
        d = rng.normal(1, 1.5, 6); M = rng.normal(size=(6, 6)); W = M @ M.T + 0.1 * np.eye(6)
        v1, f1 = nngls(d, W, A)
        L = np.linalg.cholesky(W)
        v2 = lsq_linear(L.T @ A, L.T @ d, bounds=(0, np.inf), method='bvls', tol=1e-12).x
        r2 = d - A @ v2; f2 = r2 @ W @ r2
        assert f1 <= f2 + 1e-8, (f1, f2)
        assert np.allclose(v1, v2, atol=1e-6)

def test_threshold_recomputed_on_the_sample_given():
    X = rng.normal(size=(1000, 4))
    mk1, _ = exceed_counts(X, 0.95)
    Xb = X[rng.integers(0, 1000, 1000)]          # bootstrap sample: thresholds must come from Xb itself
    mk2, _ = exceed_counts(Xb, 0.95)
    assert np.all(mk1 == 50)
    assert np.all(mk2 <= 50) and np.all(mk2 >= 40)   # ties from duplicated rows can only reduce counts

def test_identical_products_give_chi_one_and_alignment():
    z = rng.normal(size=600); X = np.column_stack([z, z, z, z])
    mk, jk = exceed_counts(X, 0.95)
    assert np.all(mk == jk)
    chi = chi_from_counts(mk, jk); assert np.all(chi >= 1 - 0.5 / (mk + 1) - 1e-12)

def test_floor_when_no_joint_exceedance():
    mk = np.array([30.] * 6); jk = np.zeros(6)
    chi = chi_from_counts(mk, jk, floor=0.5)
    assert np.allclose(chi, 0.5 / 31); assert np.all(np.isfinite(d_from_chi(chi)))

def test_d_inverts_hr_formula():
    from scipy.stats import norm
    s = np.linspace(0.1, 4, 20); chi = 2 * norm.cdf(-s / 2)
    assert np.allclose(np.sqrt(d_from_chi(chi)), s)

def test_pvalue_and_interval_levels():
    A = design(4); v = np.array([.5, 1, 1.5, 2.]); d = A @ v
    D = d + rng.normal(0, 0.2, size=(999, 6))
    t = ttc_fit(d, D)
    assert 0 < t['p_boot'] <= 1 and abs(t['p_boot'] * 1000 - round(t['p_boot'] * 1000)) < 1e-9   # (1+r)/(B+1)
    assert np.all(t['lo'] <= np.sqrt(v) + 0.2) and np.all(t['hi'] >= np.sqrt(v) - 0.2)

def test_recentred_world_satisfies_null_in_mean():
    A = design(4); d = np.array([2., 3, 4, 5, 6, 8]); D = d + rng.normal(0, .3, size=(4000, 6))
    Wi = np.linalg.inv(np.cov(D, rowvar=False)); v, _ = nngls(d, Wi, A)
    Dc = D - d + A @ v
    assert np.allclose(Dc.mean(0), A @ v, atol=0.03)

if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); n += 1; print('ok', name)
    print(n, 'tests passed')

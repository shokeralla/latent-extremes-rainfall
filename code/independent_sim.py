"""Independent re-implementation of the tail triple collocation simulation (audit check).

Differences from sim/ttcsim.c, on purpose:
  * random numbers: numpy PCG64 (C engine: xoshiro256+ with Box-Muller);
  * signal: scipy.stats.invweibull variates and a Gaussian-copula AR(1) built with scipy.stats.norm (C: inverse transform by hand);
  * errors: numpy multivariate_normal (C: own Cholesky);
  * exceedances: full ranking with scipy.stats.rankdata, top round((1-u) n) values (C: quickselect threshold);
  * constrained fit: scipy.optimize.lsq_linear (bounded-variable least squares) on the whitened system
    (C: exact enumeration of the 2^K faces).
The estimator definitions (floor on chi, recentring, percentile intervals) are the same, because they define the
procedure under test. Results are compared with the C engine within Monte Carlo error.
Usage: python code/independent_sim.py SCEN R B seed [phi]
"""
import json, os, sys, time
import numpy as np
from scipy.stats import rankdata, norm, invweibull
from scipy.optimize import lsq_linear

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scen = sys.argv[1]; R = int(sys.argv[2]); B = int(sys.argv[3]); seed = int(sys.argv[4]); phi = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
rng = np.random.default_rng(seed)
NSEA, M, u, alpha = 24, 125, 0.95, 3.0
sig = np.array([0.8, 1.2, 1.6, 2.0])
C = np.diag(sig ** 2)
if scen == 'S2':
    C[0, 1] = C[1, 0] = 0.5 * sig[0] * sig[1]
if scen == 'S4':
    C = np.diag([-0.2, 1, 1, 1]) + np.ones((4, 4))
PK = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
A = np.zeros((6, 4))
for r, (k, l) in enumerate(PK):
    A[r, k] = A[r, l] = 1
n = NSEA * M; nex = int(round((1 - u) * n))


def simulate():
    g = np.empty((NSEA, M))
    g[:, 0] = rng.standard_normal(NSEA)
    for t in range(1, M):
        g[:, t] = phi * g[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(NSEA)
    U = norm.cdf(g.ravel())
    lz = np.log(invweibull.ppf(U, alpha))
    X = rng.multivariate_normal(np.zeros(4), C, size=n) / alpha
    return (lz[:, None] + X).reshape(NSEA, M, 4)


def dvec(Y):
    Z = Y.reshape(-1, 4)
    E = np.column_stack([rankdata(Z[:, k], method='ordinal') > len(Z) - nex for k in range(4)])
    out = []
    for k, l in PK:
        mk = E[:, k].sum(); jk = (E[:, k] & E[:, l]).sum()
        chi = jk / mk; fl = 0.5 / (mk + 1); chi = min(max(chi, fl), 1 - fl)
        out.append((2 * norm.ppf(1 - chi / 2)) ** 2)
    return np.array(out)


def fit(d, L):
    r = lsq_linear(L.T @ A, L.T @ d, bounds=(0, np.inf), method='bvls', tol=1e-12)
    v = r.x; e = d - A @ v
    return v, float(e @ (L @ L.T) @ e)


rows = []; t0 = time.time()
for rep in range(R):
    Y = simulate(); d = dvec(Y)
    D = np.array([dvec(Y[rng.integers(0, NSEA, NSEA)]) for _ in range(B)])
    Wi = np.linalg.inv(np.cov(D, rowvar=False) + 1e-9 * np.eye(6)); L = np.linalg.cholesky(Wi)
    v, J = fit(d, L); Av = A @ v
    S = np.array([np.sqrt(fit(x, L)[0]) for x in D])
    Jc = np.array([fit(x - d + Av, L)[1] for x in D])
    lo, hi = np.percentile(S, [2.5, 97.5], axis=0)
    rows.append(np.r_[np.sqrt(v), lo, hi, J, (1 + np.sum(Jc >= J)) / (B + 1)])
rows = np.array(rows)
res = dict(scenario=scen, phi=phi, R=R, B=B, seconds=round(time.time() - t0),
           reject=round(float((rows[:, 13] < 0.05).mean()), 4), mean_sigma=rows[:, :4].mean(0).round(3).tolist(),
           sd_sigma=rows[:, :4].std(0).round(3).tolist())
tc = json.load(open(os.path.join(ROOT, 'results', 'target_coverage.json')))
key = {'S1': 'S1_rerank', 'S6': 'S6_phi08'}.get(scen)
if key:
    t = np.array(tc[key]['target_sigma_u'])
    res['coverage_vs_target'] = (((rows[:, 4:8] <= t) & (t <= rows[:, 8:12])).mean(0)).round(3).tolist()
os.makedirs(os.path.join(ROOT, 'results', 'independent'), exist_ok=True)
json.dump(res, open(os.path.join(ROOT, 'results', 'independent', f'{scen}_phi{phi}.json'), 'w'), indent=1)
print(res)

"""Finite-threshold target sigma_k(u) of tail triple collocation, and coverage of the bootstrap
intervals for it (Section 6.4).

For the simulation designs with independent log-Gaussian errors and a Frechet(alpha) signal, the
population quantities are computed by numerical integration (no Monte Carlo error):
  chi_kl(u) = P(Y_k > q_k(u), Y_l > q_l(u)) / (1-u),  d_kl(u) = {2 Phi^{-1}(1 - chi_kl(u)/2)}^2,
  v(u) = argmin_{v>=0} (d(u) - A v)' Omega(u)^{-1} (d(u) - A v),  sigma_k(u) = v_k(u)^{1/2},
with Omega(u) the covariance of d-hat, estimated from the Monte Carlo replicates of each design.
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import integrate, optimize
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ttc_lib import design, nngls, pairs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
alpha = 3.0
# log Z = -(1/alpha) log(-log U): Gumbel law, F(x) = exp(-exp(-alpha x))
f_lz = lambda x: alpha * np.exp(-alpha * x - np.exp(-alpha * x))
F_lz = lambda x: np.exp(-np.exp(-alpha * x))

LIM = (-3, 15); EPS = 1.49e-8

def sf_err(z, tau):
    return (z < 0).astype(float) if tau == 0 else norm.sf(z / tau)

def marg_sf(y, tau):
    if tau == 0:
        return 1 - F_lz(y)
    return integrate.quad(lambda x: f_lz(x) * norm.sf((y - x) / tau), *LIM, limit=400, points=[y], epsabs=EPS, epsrel=EPS)[0]

def chi_u(sig, u):
    tau = np.asarray(sig) / alpha
    q = [optimize.brentq(lambda y: marg_sf(y, t) - (1 - u), -2, 10, xtol=1e-12) for t in tau]
    out = []
    for k, l in pairs(4):
        f = lambda x: f_lz(x) * sf_err(np.atleast_1d(q[k] - x), tau[k])[0] * sf_err(np.atleast_1d(q[l] - x), tau[l])[0]
        j = integrate.quad(f, *LIM, limit=400, points=[q[k], q[l]], epsabs=EPS, epsrel=EPS)[0]
        out.append(j / (1 - u))
    return np.array(out)

designs = {'S1_rerank': ([0.8, 1.2, 1.6, 2.0], 0.95), 'S1_fixed': ([0.8, 1.2, 1.6, 2.0], 0.95),
           'S1_u98': ([0.8, 1.2, 1.6, 2.0], 0.98), 'S5_nearzero': ([0.1, 1.2, 1.6, 2.0], 0.95),
           'S6_phi05': ([0.8, 1.2, 1.6, 2.0], 0.95), 'S6_phi08': ([0.8, 1.2, 1.6, 2.0], 0.95),
           'S6_phi08_fixed': ([0.8, 1.2, 1.6, 2.0], 0.95), 'S6_phi095': ([0.8, 1.2, 1.6, 2.0], 0.95),
           'S7_space': ([0.8, 1.2, 1.6, 2.0], 0.95), 'S10_n96_u95': ([0.8, 1.2, 1.6, 2.0], 0.95),
           'S10_n96_u98': ([0.8, 1.2, 1.6, 2.0], 0.98), 'S11_zero': ([0.0, 1.2, 1.6, 2.0], 0.95)}
A = design(4); cache = {}; res = {}
for name, (sig, u) in designs.items():
    key = (tuple(sig), u)
    if key not in cache:
        cache[key] = chi_u(sig, u)
    chi = cache[key]; d = (2 * norm.ppf(1 - chi / 2)) ** 2
    D = pd.read_csv(os.path.join(ROOT, 'sim', 'out', name + '.csv'))
    Dh = D[['d1', 'd2', 'd3', 'd4', 'd5', 'd6']].to_numpy()
    Wi = np.linalg.inv(np.cov(Dh, rowvar=False))
    v, J = nngls(d, Wi, A); vI, _ = nngls(d, np.eye(6), A)
    t = np.sqrt(v)
    half = len(Dh) // 2   # Monte Carlo uncertainty of the target: weights from each half of the replicates
    th = [np.sqrt(nngls(d, np.linalg.inv(np.cov(Dh[sl], rowvar=False)), A)[0]) for sl in (slice(0, half), slice(half, None))]
    lo = D[['lo1', 'lo2', 'lo3', 'lo4']].to_numpy(); hi = D[['hi1', 'hi2', 'hi3', 'hi4']].to_numpy()
    S = D[['s1', 's2', 's3', 's4']].to_numpy()
    cov = ((lo <= t) & (t <= hi)).mean(0)
    res[name] = dict(u=u, chi_u=chi.round(4).tolist(), target_sigma_u=t.round(3).tolist(),
                     target_identity_weight=np.sqrt(vI).round(3).tolist(), J_population=round(float(J), 4),
                     target_half_samples=[x.round(3).tolist() for x in th],
                     interval_misses_below=((hi < t).mean(0)).round(3).tolist(), interval_misses_above=((lo > t).mean(0)).round(3).tolist(),
                     mean_width=(hi - lo).mean(0).round(3).tolist(), rmse_vs_target=np.sqrt(((S - t) ** 2).mean(0)).round(3).tolist(),
                     sigma_limit=sig, bias_vs_target=(S.mean(0) - t).round(3).tolist(),
                     coverage_vs_target=cov.round(3).tolist(), mcse=np.sqrt(cov * (1 - cov) / len(D)).round(3).tolist())
    print(name, res[name]['target_sigma_u'], res[name]['bias_vs_target'], res[name]['coverage_vs_target'], round(J, 4), flush=True)
# numerical stability of the integration: repeat one design with a wider range and tighter tolerance
LIM = (-6, 30); EPS = 1e-11
res['integration_check'] = dict(default=cache[((0.8, 1.2, 1.6, 2.0), 0.95)].round(6).tolist(),
                                wider_tighter=chi_u([0.8, 1.2, 1.6, 2.0], 0.95).round(6).tolist())
json.dump(res, open(os.path.join(ROOT, 'results', 'target_coverage.json'), 'w'), indent=1)

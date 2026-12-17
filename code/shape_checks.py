"""GPD shape of JJAS wet-day excesses: common shape with site scales vs site-specific shapes, 999 season-block
bootstrap samples (audit round V5). Writes results/shape_checks.json."""
import json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BS = int(os.environ.get('NBOOT_SHAPE', 999))
PRODS = ['CHIRPS', 'ERA5Land', 'IMERG', 'PERSIANN']
W = pd.read_csv(os.path.join(ROOT, 'data', 'daily_wide_1981_2024.csv.gz'), parse_dates=['date'])
W = W[(W.date.dt.year >= 2001) & W.date.dt.month.isin([6, 7, 8, 9]) & (W.site != 'Atbara')].dropna(subset=PRODS)
W['year'] = W.date.dt.year
SITES = sorted(W.site.unique()); YEARS = np.sort(W.year.unique())
rng = np.random.default_rng(20261217)
BOOT = [rng.choice(YEARS, len(YEARS), replace=True) for _ in range(BS)]

def nll_grad(th, x, g, S):
    """GPD negative log-likelihood with common shape th[0] and log-scales th[1:], analytic gradient."""
    xi, ls = th[0], th[1:]; sc = np.exp(ls)[g]; t = x / sc; a = 1 + xi * t
    if np.any(a <= 0):
        return 1e12, np.zeros_like(th)
    la = np.log(a)
    if abs(xi) < 1e-8:
        f = np.sum(np.log(sc) + t); dxi = np.sum(-t ** 2 / 2 + t); dl = 1 - t
    else:
        f = np.sum(np.log(sc) + (1 + 1 / xi) * la)
        dxi = np.sum(-la / xi ** 2 + (1 + 1 / xi) * t / a)
        dl = 1 - (1 + 1 / xi) * xi * t / a
    return f, np.r_[dxi, np.bincount(g, weights=dl, minlength=S)]

def fit_common(ex):
    x = np.concatenate(ex); g = np.concatenate([np.full(len(e), i) for i, e in enumerate(ex)]); S = len(ex)
    th0 = np.r_[0.05, [np.log(e.mean()) for e in ex]]
    r = minimize(nll_grad, th0, args=(x, g, S), jac=True, method='L-BFGS-B'); return r.x[0], r.fun

def fit_single(e):
    r = minimize(nll_grad, np.r_[0.05, np.log(e.mean())], args=(e, np.zeros(len(e), int), 1), jac=True, method='L-BFGS-B')
    return r.x[0], r.fun

data = {p: {s: {y: h[p].to_numpy() for y, h in W[W.site == s].groupby('year')} for s in SITES} for p in PRODS}
def excess(p, qw, yrs):
    out = []
    for s in SITES:
        x = np.concatenate([data[p][s][y] for y in yrs]); x = x[x >= 1.0]; th = np.quantile(x, qw); out.append(x[x > th] - th)
    return out

res = {}
for p in PRODS:
    res[p] = {}
    for qw in (0.85, 0.90, 0.95):
        ex = excess(p, qw, YEARS); xi, nc = fit_common(ex)
        fs = [fit_single(e) for e in ex]; ns = sum(f[1] for f in fs)
        lr = 2 * (nc - ns)
        bt = np.array([fit_common(excess(p, qw, yy))[0] for yy in BOOT])
        res[p][str(qw)] = dict(common=round(float(xi), 3), ci=np.percentile(bt, [2.5, 97.5]).round(3).tolist(),
                               ci_first_half_boot=np.percentile(bt[:BS // 2], [2.5, 97.5]).round(3).tolist(),
                               site_range=[round(float(min(f[0] for f in fs)), 3), round(float(max(f[0] for f in fs)), 3)],
                               LR=round(float(lr), 2), p_common_vs_site=round(float(1 - chi2.cdf(lr, len(SITES) - 1)), 4))
    print(p, res[p], flush=True)
res['B_shape'] = BS
json.dump(res, open(os.path.join(ROOT, 'results', 'shape_checks.json'), 'w'), indent=1)

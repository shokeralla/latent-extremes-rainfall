"""Sudan application: tail dependence, tail triple collocation, per-site and leave-one-site-out
analyses, sensitivity to the treatment of zero rainfall, and stability of marginal shape estimates.
Writes results/*.json and figures/*.pdf. Run from the package root: python code/application.py
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import genpareto
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ttc_lib import pairs, exceed_counts, chi_from_counts, d_from_chi, ttc_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results'); os.makedirs(RES, exist_ok=True)
B = int(os.environ.get('NBOOT', 999)); SEED = 20261217
PRODS = ['CHIRPS', 'ERA5Land', 'IMERG', 'PERSIANN']
PR = [f'{PRODS[k]}-{PRODS[l]}' for k, l in pairs(4)]

W = pd.read_csv(os.path.join(ROOT, 'data', 'daily_wide_1981_2024.csv.gz'), parse_dates=['date'])
W = W[(W.date.dt.year >= 2001) & W.date.dt.month.isin([6, 7, 8, 9]) & (W.site != 'Atbara')].dropna(subset=PRODS)
W['year'] = W.date.dt.year
SITES = sorted(W.site.unique()); YEARS = np.sort(W.year.unique())
rng = np.random.default_rng(SEED)
BOOT_YEARS = [rng.choice(YEARS, len(YEARS), replace=True) for _ in range(B)]   # shared by all analyses


def site_blocks(df):
    """dict site -> dict year -> (n_y, K) array"""
    out = {}
    for s, g in df.groupby('site'):
        out[s] = {y: h[PRODS].to_numpy() for y, h in g.groupby('year')}
    return out


def counts(blocks, sites, u, years=None):
    mk = np.zeros(6); jk = np.zeros(6)
    for s in sites:
        yy = YEARS if years is None else years
        X = np.vstack([blocks[s][y] for y in yy if y in blocks[s]])
        a, b = exceed_counts(X, u); mk += a; jk += b
    return mk, jk


def analyse(blocks, sites, us):
    """chi and d for thresholds us, point estimate and bootstrap (years resampled jointly across sites,
    margins re-estimated in every replicate)."""
    est = {u: counts(blocks, sites, u) for u in us}
    boot = {u: [] for u in us}
    for yy in BOOT_YEARS:
        Xs = {s: np.vstack([blocks[s][y] for y in yy if y in blocks[s]]) for s in sites}
        for u in us:
            mk = np.zeros(6); jk = np.zeros(6)
            for s in sites:
                a, b = exceed_counts(Xs[s], u); mk += a; jk += b
            boot[u].append((mk, jk))
    out = {}
    for u in us:
        chi = chi_from_counts(*est[u]); chib = np.array([chi_from_counts(*c) for c in boot[u]])
        d = d_from_chi(chi); Db = d_from_chi(chib)
        out[u] = dict(chi=chi, chi_lo=np.percentile(chib, 2.5, 0), chi_hi=np.percentile(chib, 97.5, 0), d=d, Db=Db,
                      jointprob=est[u][1] / est[u][0] * (1 - u))
    return out


def chibar(blocks, sites, u):
    def f(Xs):
        tot_j = np.zeros(6); tot_n = 0
        for X in Xs:
            n = len(X); q = np.sort(X, axis=0)[int(np.ceil(u * n)) - 1]; E = X > q
            tot_j += np.array([(E[:, k] & E[:, l]).sum() for k, l in pairs(4)]); tot_n += n
        pj = tot_j / tot_n
        return 2 * np.log(1 - u) / np.log(pj) - 1
    est = f([np.vstack([blocks[s][y] for y in YEARS]) for s in sites])
    bt = np.array([f([np.vstack([blocks[s][y] for y in yy]) for s in sites]) for yy in BOOT_YEARS])
    return est, np.percentile(bt, 2.5, 0), np.percentile(bt, 97.5, 0)


def ttc_summary(r):
    t = ttc_fit(r['d'], r['Db'])
    return {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else (round(float(v), 4) if v == v else None))
            for k, v in t.items()}


results = {}
blocks = site_blocks(W)

# 1. main analysis
US = [0.90, 0.925, 0.95, 0.97, 0.98, 0.99]
main = analyse(blocks, SITES, US)
results['chi'] = {str(u): {p: [round(main[u]['chi'][i], 3), round(main[u]['chi_lo'][i], 3), round(main[u]['chi_hi'][i], 3)]
                           for i, p in enumerate(PR)} for u in US}
cb = chibar(blocks, SITES, 0.95)
results['chibar_095'] = {p: [round(cb[0][i], 3), round(cb[1][i], 3), round(cb[2][i], 3)] for i, p in enumerate(PR)}
results['ttc'] = {str(u): ttc_summary(main[u]) for u in [0.90, 0.925, 0.95, 0.97, 0.98]}
sat = [0, 2, 3]   # CHIRPS, IMERG, PERSIANN: three-product exact identification at u=0.95
idx3 = [i for i, (k, l) in enumerate(pairs(4)) if k in sat and l in sat]
r3 = dict(d=main[0.95]['d'][idx3], Db=main[0.95]['Db'][:, idx3])
results['ttc_satellite_only_095'] = ttc_summary(r3)
print('main done', flush=True)

# 2. per site and leave-one-site-out at u = 0.95
results['per_site'] = {}; results['loso'] = {}
for s in SITES:
    r = analyse(blocks, [s], [0.95])[0.95]
    results['per_site'][s] = dict(chi=np.round(r['chi'], 3).tolist(), **ttc_summary(r))
    r = analyse(blocks, [x for x in SITES if x != s], [0.95])[0.95]
    results['loso'][s] = ttc_summary(r)
print('per-site done', flush=True)

# 3. zero-rainfall sensitivity at u = 0.95 (and 0.98)
wetness = W.groupby('site')['CHIRPS'].mean().sort_values()
dry, wet = list(wetness.index[:6]), list(wetness.index[6:])
results['dry_sites'], results['wet_sites'] = dry, wet
sens = {}
def variant(df, name, sites=SITES):
    b = site_blocks(df); r = analyse(b, sites, [0.95, 0.98])
    sens[name] = {str(u): dict(n=int(len(df[df.site.isin(sites)])), chi=np.round(r[u]['chi'], 3).tolist(), **ttc_summary(r[u]))
                  for u in (0.95, 0.98)}
variant(W, 'all_days')
variant(W[(W[PRODS] >= 1.0).any(axis=1)], 'any_product_ge_1mm')
variant(W[(W[PRODS] >= 0.1).any(axis=1)], 'any_product_ge_0.1mm')
variant(W[(W[PRODS] >= 1.0).all(axis=1)], 'all_products_ge_1mm')
variant(W, 'dry_sites_all_days', dry)
variant(W, 'wet_sites_all_days', wet)
results['zero_sensitivity'] = sens
results['zero_fraction'] = {p: round(float((W[p] < 0.1).mean()), 3) for p in PRODS}
results['disagree_on_occurrence'] = round(float(((W[PRODS] >= 1).any(axis=1) & (W[PRODS] < 0.1).any(axis=1)).mean()), 3)
print('zero sensitivity done', flush=True)

# 4. marginal shape: common GPD shape across sites with site-specific scales, several thresholds
def common_shape(excesses):
    def nll(th):
        xi = th[0]; out = 0.0
        for e, ls in zip(excesses, th[1:]):
            out -= genpareto.logpdf(e, xi, scale=np.exp(ls)).sum()
        return out if np.isfinite(out) else 1e12
    th0 = np.r_[0.05, [np.log(e.mean()) for e in excesses]]
    return minimize(nll, th0, method='L-BFGS-B').x[0]

def excesses(df, p, qwet, yrs=None):
    out = []
    for s in SITES:
        g = df[df.site == s]
        if yrs is not None:
            g = pd.concat([g[g.year == y] for y in yrs])
        x = g[p].to_numpy(); x = x[x >= 1.0]
        th = np.quantile(x, qwet); out.append(x[x > th] - th)
    return out

BS = int(os.environ.get('NBOOT_SHAPE', 200))
shape = {}
for p in PRODS:
    shape[p] = {}
    for qw in (0.85, 0.90, 0.95):
        est = common_shape(excesses(W, p, qw))
        bt = [common_shape(excesses(W, p, qw, yy)) for yy in BOOT_YEARS[:BS]]
        shape[p][str(qw)] = [round(est, 3), round(float(np.percentile(bt, 2.5)), 3), round(float(np.percentile(bt, 97.5)), 3)]
    print('shape', p, shape[p], flush=True)
results['gpd_common_shape'] = shape
results['B'] = B; results['B_shape'] = BS; results['n_site_days'] = int(len(W))
json.dump(results, open(os.path.join(RES, 'application.json'), 'w'), indent=1)
print('saved')

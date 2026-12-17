"""Additional checks for Section 7 (audit round V5). Writes results/application_checks.json."""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import genpareto, chi2
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ttc_lib import pairs, chi_from_counts, d_from_chi, ttc_fit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = int(os.environ.get('NBOOT', 999)); BS = int(os.environ.get('NBOOT_SHAPE', 999))
PRODS = ['CHIRPS', 'ERA5Land', 'IMERG', 'PERSIANN']
ALL = pd.read_csv(os.path.join(ROOT, 'data', 'daily_wide_1981_2024.csv.gz'), parse_dates=['date'])
ALL['year'] = ALL.date.dt.year
out = {}

# ---------- data flow and exclusion criterion ----------
J0 = ALL[(ALL.year >= 2001) & ALL.date.dt.month.isin([6, 7, 8, 9])]
out['flow'] = dict(rows_13_sites_JJAS_2001_2024=int(len(J0)),
                   rows_with_any_missing=int(J0[PRODS].isna().any(axis=1).sum()),
                   missing_by_product=J0[PRODS].isna().sum().astype(int).to_dict())
wet = J0.groupby('site')[PRODS].apply(lambda g: (g >= 1).sum() / g.notna().sum() * 122).round(1)
out['wet_days_per_season'] = wet.to_dict(orient='index')
J = J0[J0.site != 'Atbara'].dropna(subset=PRODS)
out['flow']['rows_analysed_12_sites'] = int(len(J))
SITES = sorted(J.site.unique()); YEARS = np.sort(J.year.unique())
rng = np.random.default_rng(20261217)
BOOT = [rng.choice(YEARS, len(YEARS), replace=True) for _ in range(B)]

def blocks_of(df):
    return {s: {y: h[PRODS].to_numpy() for y, h in g.groupby('year')} for s, g in df.groupby('site')}

def exceed(X, u):
    n = len(X); q = np.sort(X, axis=0)[int(np.ceil(u * n)) - 1]; return X > q, q

def counts(Xs, u, reverse=False):
    mk = np.zeros(6); jk = np.zeros(6)
    for X in Xs:
        E, _ = exceed(X, u)
        for i, (k, l) in enumerate(pairs(4)):
            a, b = (l, k) if reverse else (k, l)
            mk[i] += E[:, a].sum(); jk[i] += (E[:, a] & E[:, b]).sum()
    return mk, jk

def analyse(bl, sites, u, years_list, floor=0.5):
    Xs = [np.vstack([bl[s][y] for y in YEARS if y in bl[s]]) for s in sites]
    d = d_from_chi(chi_from_counts(*counts(Xs, u), floor=floor))
    Db = np.array([d_from_chi(chi_from_counts(*counts([np.vstack([bl[s][y] for y in yy if y in bl[s]]) for s in sites], u), floor=floor))
                   for yy in years_list])
    return d, Db

def summ(t):
    return {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else (round(float(v), 4) if v == v else None)) for k, v in t.items()}

bl = blocks_of(J)

# ---------- 1. per-site and leave-one-out at the thresholds where pooled J rejected ----------
for u in (0.90, 0.925):
    ps, lo = {}, {}
    for s in SITES:
        ps[s] = summ(ttc_fit(*analyse(bl, [s], u, BOOT)))
        lo[s] = summ(ttc_fit(*analyse(bl, [x for x in SITES if x != s], u, BOOT)))
    out[f'per_site_{u}'] = ps; out[f'loso_{u}'] = lo
    print('per-site', u, 'min p', min(v['p_boot'] for v in ps.values()), 'loso p range',
          min(v['p_boot'] for v in lo.values()), max(v['p_boot'] for v in lo.values()), flush=True)

# ---------- 2. weights: condition numbers, identity weights; floor sensitivity ----------
out['weights'] = {}
for u in (0.90, 0.925, 0.95, 0.97, 0.98):
    d, Db = analyse(bl, SITES, u, BOOT)
    g = ttc_fit(d, Db); i = ttc_fit(d, Db, weights='identity')
    out['weights'][str(u)] = dict(cond_Omega=round(g['cond_Omega'], 1), sigma_gls=np.round(g['sigma'], 3).tolist(),
                                  sigma_identity=np.round(i['sigma'], 3).tolist())
zero_joint = {}
for u in (0.95, 0.98, 0.99):
    zj = 0; tot = 0
    for s in SITES:
        X = np.vstack([bl[s][y] for y in YEARS]); mk, jk = counts([X], u); zj += int((jk == 0).sum()); tot += 6
    zero_joint[str(u)] = f'{zj} of {tot} site-pairs'
out['zero_joint_exceedances_single_site'] = zero_joint
out['floor_sensitivity_per_site_095'] = {}
for fl in (0.1, 0.5, 1.0):
    sig = [ttc_fit(*analyse(bl, [s], 0.95, BOOT[:199], floor=fl))['sigma'] for s in SITES]
    out['floor_sensitivity_per_site_095'][str(fl)] = np.round(np.array(sig).mean(0), 3).tolist()
print('weights/floor done', flush=True)

# ---------- 3. ties and symmetry ----------
sym = {}
for u in (0.90, 0.95, 0.98, 0.99):
    Xs = [np.vstack([bl[s][y] for y in YEARS]) for s in SITES]
    a = chi_from_counts(*counts(Xs, u)); b = chi_from_counts(*counts(Xs, u, reverse=True))
    ties = 0; nexc = {p: 0 for p in PRODS}
    for X in Xs:
        E, q = exceed(X, u)
        for k, p in enumerate(PRODS):
            ties += int((X[:, k] == q[k]).sum() - 1); nexc[p] += int(E[:, k].sum())
    sym[str(u)] = dict(max_abs_chi_kl_minus_chi_lk=round(float(np.abs(a - b).max()), 4), extra_ties_at_thresholds=ties,
                       exceedances=nexc, nominal=int(sum(round((1 - u) * len(X)) for X in Xs)))
out['ties_symmetry'] = sym

# ---------- 4. temporal split ----------
split = {}
for name, yrs in (('2001-2012', range(2001, 2013)), ('2013-2024', range(2013, 2025))):
    yrs = np.array(list(yrs)); r2 = np.random.default_rng(7); bt = [r2.choice(yrs, len(yrs), replace=True) for _ in range(B)]
    sub = J[J.year.isin(yrs)]; b2 = blocks_of(sub)
    Xs = [np.vstack([b2[s][y] for y in yrs]) for s in SITES]
    chi = chi_from_counts(*counts(Xs, 0.95))
    def an(yy_list):
        return np.array([d_from_chi(chi_from_counts(*counts([np.vstack([b2[s][y] for y in yy]) for s in SITES], 0.95))) for yy in yy_list])
    t = ttc_fit(d_from_chi(chi), an(bt))
    split[name] = dict(chi=np.round(chi, 3).tolist(), **summ(t))
out['temporal_split_095'] = split
print('split done', flush=True)

# ---------- 5. seasonal maxima: spread between products (replaces an undocumented number) ----------
M = J.groupby(['site', 'year'])[PRODS].max()
mean_max = M.groupby(level=0).mean()
ratio = (mean_max.max(axis=1) / mean_max.min(axis=1))
out['mean_seasonal_max_by_site'] = mean_max.round(1).to_dict(orient='index')
out['ratio_largest_to_smallest_product_mean_seasonal_max'] = dict(median=round(float(ratio.median()), 2),
                                                                     min=round(float(ratio.min()), 2), max=round(float(ratio.max()), 2))

out['B'] = B
json.dump(out, open(os.path.join(ROOT, 'results', 'application_checks.json'), 'w'), indent=1)
print('saved')

"""Section 2 evidence: agreement between products and comparison with gauges (1981-1990).
Writes results/descriptive.json. Run from the package root: python code/descriptive.py
"""
import json, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
P = ['CHIRPS', 'ERA5Land', 'IMERG', 'PERSIANN']
W = pd.read_csv(os.path.join(ROOT, 'data', 'daily_wide_1981_2024.csv.gz'), parse_dates=['date'])
W = W[W.site != 'Atbara']; W['year'] = W.date.dt.year
J = W[W.date.dt.month.isin([6, 7, 8, 9]) & (W.year >= 2001)].dropna(subset=P)
out = {}
pr = [(a, b) for i, a in enumerate(P) for b in P[i + 1:]]

# daily Spearman correlations, all JJAS days and heavy days (either product of the pair >= threshold)
out['spearman_all'] = {f'{a}-{b}': round(spearmanr(J[a], J[b])[0], 2) for a, b in pr}
for thr in (5, 20):
    # Spearman correlation on days when one product of the pair is >= thr (both conditioning directions);
    # note that such conditional correlations are affected by selection on one variable.
    out[f'spearman_given_ge_{thr}mm'] = {}
    for a, b in pr:
        ga, gb = J[J[a] >= thr], J[J[b] >= thr]
        out[f'spearman_given_ge_{thr}mm'][f'{a}-{b}'] = dict(given_first=[round(spearmanr(ga[a], ga[b])[0], 2), int(len(ga))],
                                                             given_second=[round(spearmanr(gb[a], gb[b])[0], 2), int(len(gb))])

# timing of the JJAS annual maximum
res = []
for (s, y), g in J.groupby(['site', 'year']):
    g = g.set_index('date'); dm = {p: g[p].idxmax() for p in P}
    for a, b in pr:
        res.append((f'{a}-{b}', abs((dm[a] - dm[b]).days)))
r = pd.DataFrame(res, columns=['pair', 'lag'])
out['annmax_same_day'] = r.groupby('pair')['lag'].apply(lambda x: round(float((x == 0).mean()), 3)).to_dict()
out['annmax_median_lag_days'] = r.groupby('pair')['lag'].median().to_dict()

# accumulation: within-site Spearman correlation of log JJAS maxima of k-day totals, IMERG-PERSIANN
acc = {}
for k in (1, 3, 5, 10):
    A = J.sort_values(['site', 'date']).groupby('site', group_keys=False)[P].apply(lambda g: g.rolling(k).sum())
    A[['site', 'year']] = J.sort_values(['site', 'date'])[['site', 'year']]
    M = A.groupby(['site', 'year'])[P].max()
    L = np.log(M.clip(lower=0.1)); L = L - L.groupby(level=0).transform('mean')
    acc[k] = {f'{a}-{b}': round(spearmanr(L[a], L[b])[0], 2) for a, b in pr}
out['accumulation_annmax_corr'] = acc

# gauges, 1981-1990, complete JJAS station-years
G = pd.read_csv(os.path.join(ROOT, 'data', 'ghcn_annmax.csv'))
G = G[G.complete & (G.year <= 1990)]
Wa = W[W.date.dt.month.isin([6, 7, 8, 9, 10]) & (W.year <= 1990)]   # gauge seasons are June-October
Pm = Wa.groupby(['site', 'year'])[['CHIRPS', 'ERA5Land', 'PERSIANN']].max().reset_index()
Z = G.merge(Pm, on=['site', 'year'])
gt = {'station_years': int(len(Z)), 'stations': sorted(Z.site.unique().tolist())}
for p in ['CHIRPS', 'PERSIANN', 'ERA5Land']:
    z = Z.dropna(subset=[p]); rho, pv = spearmanr(z.annmax_mm, z[p])
    zc = z.assign(g=np.log(z.annmax_mm) - np.log(z.annmax_mm).groupby(z.site).transform('mean'),
                  q=np.log(z[p]) - np.log(z[p]).groupby(z.site).transform('mean'))
    rho_w, pv_w = spearmanr(zc.g, zc.q)
    same = [int(h.loc[h.annmax_mm.idxmax(), 'year'] == h.loc[h[p].idxmax(), 'year']) for s, h in z.groupby('site')]
    gt[p] = dict(n=int(len(z)), spearman_pooled=round(rho, 2), p_pooled=round(pv, 3), spearman_within_site=round(rho_w, 2), p_within_site=round(pv_w, 3),
                 median_ratio_gauge_over_product=round(float((z.annmax_mm / z[p]).median()), 2),
                 same_wettest_year=f'{sum(same)}/{len(same)}')
D = pd.read_csv(os.path.join(ROOT, 'data', 'ghcn_daily.csv'), parse_dates=['date'])
D = D[(D.date.dt.year.between(1983, 1990)) & D.date.dt.month.isin([6, 7, 8, 9, 10])]
D = D.merge(G[['site', 'year']].assign(ok=1), left_on=['site', D.date.dt.year], right_on=['site', 'year'])
D = D.merge(W[['site', 'date'] + ['CHIRPS', 'ERA5Land', 'PERSIANN']], on=['site', 'date'])
H = D[D.rain_mm >= 20]
gt['gauge_heavy_days'] = int(len(H))
Wi = W.set_index(['site', 'date'])
for p in ['CHIRPS', 'PERSIANN', 'ERA5Land']:
    nb = []
    for _, row in H.iterrows():
        vals = [Wi[p].get((row.site, row.date + pd.Timedelta(days=dd)), np.nan) for dd in (-1, 0, 1)]
        nb.append(np.nanmax(vals))
    gt[p].update(same_day_ge10=round(float((H[p] >= 10).mean()), 2), pm1_ge10=round(float((np.array(nb) >= 10).mean()), 2),
                 median_ratio_heavy_day=round(float((H[p] / H.rain_mm).median()), 2))
out['gauges'] = gt
json.dump(out, open(os.path.join(ROOT, 'results', 'descriptive.json'), 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

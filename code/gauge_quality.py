"""Quality report for the public gauge records (documents why only GHCN-Daily 1981-1990 is used).
Writes results/gauge_quality.csv and results/gauge_quality_summary.json."""
import json, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for src in ('ghcn', 'gsod'):
    D = pd.read_csv(os.path.join(ROOT, 'data', f'{src}_daily.csv'), parse_dates=['date'])
    D = D[D.date.dt.month.isin([6, 7, 8, 9, 10]) & (D.date.dt.year >= 1981)]
    D['year'] = D.date.dt.year
    for (s, y), g in D.groupby(['site', 'year']):
        r = g.rain_mm.dropna(); heavy = r[r >= 20]
        vc = r[r >= 20].round(1).value_counts()
        rep = int(vc[vc >= 3].sum())        # heavy values that occur three or more times in one season
        rows.append(dict(source=src.upper(), site=s, year=y, days=int(r.size), complete=bool(r.size >= 140),
                         zero_share=round(float((r == 0).mean()), 3) if r.size else np.nan,
                         heavy_days=int(heavy.size), heavy_repeated=rep, max_mm=float(r.max()) if r.size else np.nan))
Q = pd.DataFrame(rows)
Q.to_csv(os.path.join(ROOT, 'results', 'gauge_quality.csv'), index=False)
summ = {}
for (src, per), g in Q.assign(per=np.where(Q.year <= 1990, '1981-1990', '1991-2024')).groupby(['source', 'per']):
    h = g.heavy_days.sum()
    summ[f'{src} {per}'] = dict(station_years=int(len(g)), complete=int(g.complete.sum()),
                               all_zero_complete_seasons=int(((g.zero_share == 1) & g.complete).sum()),
                               heavy_days=int(h), share_heavy_in_repeated_values=round(float(g.heavy_repeated.sum() / h), 3) if h else None)
for src in ('ghcn', 'gsod'):
    D = pd.read_csv(os.path.join(ROOT, 'data', f'{src}_daily.csv'), parse_dates=['date'])
    D = D[D.date.dt.month.isin([6, 7, 8, 9, 10])]
    for per, sub in (('1981-1990', D[D.date.dt.year <= 1990]), ('1991-2024', D[D.date.dt.year > 1990])):
        h = sub[sub.rain_mm >= 20]; vc = h.rain_mm.round(1).value_counts()
        g = sub.groupby([sub.site, sub.date.dt.year]).rain_mm.agg(n='size', z=lambda x: (x == 0).mean())
        summ[f'{src.upper()} {per}'].update(
            top_heavy_values={str(k): int(v) for k, v in vc.head(5).items()},
            share_heavy_in_values_seen_10_times=round(float(vc[vc >= 10].sum() / len(h)), 3) if len(h) else None,
            seasons_ge100_days=int((g.n >= 100).sum()), of_which_ge95pct_zeros=int(((g.n >= 100) & (g.z >= 0.95)).sum()))
json.dump(summ, open(os.path.join(ROOT, 'results', 'gauge_quality_summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))

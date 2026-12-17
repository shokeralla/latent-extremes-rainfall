"""Day-boundary check: chi(0.95) between products when one series is shifted by -1, 0, +1 day."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = ['CHIRPS', 'ERA5Land', 'IMERG', 'PERSIANN']
W = pd.read_csv(os.path.join(ROOT, 'data', 'daily_wide_1981_2024.csv.gz'), parse_dates=['date'])
W = W[(W.date.dt.year >= 2001) & (W.site != 'Atbara')].sort_values(['site', 'date'])
out = {}
for lag in (-1, 0, 1):
    res = {}
    for i, a in enumerate(P):
        for b in P[i + 1:]:
            mk = jk = 0
            for s, g in W.groupby('site'):
                g = g.copy(); g['b'] = g[b].shift(-lag)       # b on day t+lag
                g = g[g.date.dt.month.isin([6, 7, 8, 9])].dropna(subset=[a, 'b'])
                n = len(g); qa = np.sort(g[a])[int(np.ceil(.95 * n)) - 1]; qb = np.sort(g['b'])[int(np.ceil(.95 * n)) - 1]
                ea, eb = g[a] > qa, g['b'] > qb; mk += ea.sum(); jk += (ea & eb).sum()
            res[f'{a}-{b}(t{lag:+d})'] = round(jk / mk, 3)
    out[str(lag)] = res
json.dump(out, open(os.path.join(ROOT, 'results', 'lag_check.json'), 'w'), indent=1)
for k, v in out.items(): print(k, v)

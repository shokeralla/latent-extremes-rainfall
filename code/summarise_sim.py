"""Summarise the Monte Carlo output of sim/ttcsim.c (sim/out/*.csv) into results/simulation.json."""
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import chi2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRUE = {  # tail-scale sigma used to generate the data (None: no true sigma defined)
    'S1': [0.8, 1.2, 1.6, 2.0], 'S2': [0.8, 1.2, 1.6, 2.0], 'S3': [0.8, 1.2, 1.6, 2.0],
    'S5': [0.1, 1.2, 1.6, 2.0], 'S6': [0.8, 1.2, 1.6, 2.0], 'S7_space': [0.8, 1.2, 1.6, 2.0],
    'S10': [0.8, 1.2, 1.6, 2.0], 'S11': [0.0, 1.2, 1.6, 2.0]}
out = {}
for f in sorted(glob.glob(os.path.join(ROOT, 'sim', 'out', '*.csv'))):
    name = os.path.basename(f)[:-4]
    d = pd.read_csv(f)
    R = len(d)
    if R == 0:
        continue
    rb = (d.pboot < 0.05).mean(); rc = ((1 - chi2.cdf(d.J, 2)) < 0.05).mean()
    res = dict(R=R, reject_boot=round(rb, 4), mcse_boot=round(np.sqrt(rb * (1 - rb) / R), 4),
               reject_chi2=round(rc, 4), mcse_chi2=round(np.sqrt(rc * (1 - rc) / R), 4),
               mean_sigma=d[['s1', 's2', 's3', 's4']].mean().round(3).tolist(),
               sd_sigma=d[['s1', 's2', 's3', 's4']].std().round(3).tolist(),
               ci_width=(d[['hi1', 'hi2', 'hi3', 'hi4']].to_numpy() - d[['lo1', 'lo2', 'lo3', 'lo4']].to_numpy()).mean(0).round(3).tolist())
    key = max((k for k in TRUE if name.startswith(k)), key=len, default=None)   # longest matching prefix
    if key:
        t = np.array(TRUE[key])
        S = d[['s1', 's2', 's3', 's4']].to_numpy()
        lo = d[['lo1', 'lo2', 'lo3', 'lo4']].to_numpy(); hi = d[['hi1', 'hi2', 'hi3', 'hi4']].to_numpy()
        cov = ((lo <= t) & (t <= hi)).mean(0)
        res.update(true_sigma=t.tolist(), bias=(S.mean(0) - t).round(3).tolist(),
                   rmse=np.sqrt(((S - t) ** 2).mean(0)).round(3).tolist(), coverage=cov.round(3).tolist(),
                   mcse_coverage=np.sqrt(cov * (1 - cov) / R).round(3).tolist())
    out[name] = res
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'results', 'simulation.json'), 'w'), indent=1)
for k, v in out.items():
    print(k, {a: v[a] for a in v if a in ('R', 'reject_boot', 'reject_chi2', 'mean_sigma', 'bias', 'coverage')})

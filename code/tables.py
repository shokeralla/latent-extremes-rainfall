"""LaTeX tables for the manuscript from results/*.json (writes results/tables.tex)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = json.load(open(os.path.join(ROOT, 'results', 'application.json')))
S = json.load(open(os.path.join(ROOT, 'results', 'simulation.json')))
TC = json.load(open(os.path.join(ROOT, 'results', 'target_coverage.json')))
f2 = lambda x: f'{x:.2f}'
out = {}
# chi table
pairs = [('CHIRPS-IMERG', 'CHIRPS--IMERG'), ('CHIRPS-PERSIANN', 'CHIRPS--PERSIANN'), ('IMERG-PERSIANN', 'IMERG--PERSIANN'),
         ('CHIRPS-ERA5Land', 'CHIRPS--ERA5-Land'), ('ERA5Land-IMERG', 'ERA5-Land--IMERG'), ('ERA5Land-PERSIANN', 'ERA5-Land--PERSIANN')]
rows = []
for k, lab in pairs:
    c = [A['chi'][u][k] for u in ('0.9', '0.95', '0.99')] + [A['chibar_095'][k]]
    rows.append(lab + ' & ' + ' & '.join(f'{f2(a)} [{f2(b)}, {f2(c_)}]' for a, b, c_ in c) + r'\\')
out['chi'] = '\n'.join(rows)
# ttc table
rows = []
for u in ('0.9', '0.925', '0.95', '0.97', '0.98'):
    t = A['ttc'][u]
    cells = [f'{f2(s)} [{f2(l)}, {f2(h)}]' for s, l, h in zip(t['sigma'], t['lo'], t['hi'])]
    rows.append(f'{float(u):.3f} & ' + ' & '.join(cells) + f" & {t['J']:.2f} & {t['p_boot']:.3f} & {t['p_chi2']:.3f}" + r'\\')
out['ttc'] = '\n'.join(rows)
# robustness table: per-site range, LOSO range, zero variants
rows = []
ps = A['per_site']; lo = A['loso']
def rng(key, d, i):
    v = [d[s]['sigma'][i] for s in d]; return f'{min(v):.2f}--{max(v):.2f}'
pmin = lambda d: min(d[s]['p_boot'] for s in d)
rows.append('Single sites (12 analyses) & ' + ' & '.join(rng('s', ps, i) for i in range(4)) + f' & {pmin(ps):.3f}' + r'\\')
rows.append('Leave one site out (12 analyses) & ' + ' & '.join(rng('s', lo, i) for i in range(4)) + f' & {pmin(lo):.3f}' + r'\\')
names = {'all_days': 'All days (main analysis)', 'any_product_ge_0.1mm': r'Days with any product $\ge0.1$\,mm',
         'any_product_ge_1mm': r'Days with any product $\ge1$\,mm', 'all_products_ge_1mm': r'Days with all products $\ge1$\,mm',
         'dry_sites_all_days': 'Six driest sites', 'wet_sites_all_days': 'Six wettest sites'}
for k, lab in names.items():
    t = A['zero_sensitivity'][k]['0.95']
    rows.append(f"{lab} ($n={t['n']}$) & " + ' & '.join(f2(x) for x in t['sigma']) + f" & {t['p_boot']:.3f}" + r'\\')
out['robust'] = '\n'.join(rows)
# shape table
rows = []
SH = json.load(open(os.path.join(ROOT, 'results', 'shape_checks.json')))
for p, lab in [('CHIRPS', 'CHIRPS'), ('IMERG', 'IMERG'), ('PERSIANN', 'PERSIANN-CDR'), ('ERA5Land', 'ERA5-Land')]:
    cells = []
    for q in ('0.85', '0.9', '0.95'):
        e = SH[p][q]; cells.append(f"{e['common']:.2f} [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}] & {e['p_common_vs_site']:.2f}")
    rows.append(lab + ' & ' + ' & '.join(cells) + r'\\')
out['shape'] = '\n'.join(rows)
# simulation table
desc = [('S1_rerank', 'S1 independent errors'), ('S1_fixed', 'S1, fixed ranks'), ('S2_pair', 'S2 one correlated pair'),
        ('S3_factor', 'S3 equal-loading common factor'), ('S4_negv', r'S4 additive, $v_1<0$'), ('S5_nearzero', r'S5 $\sigma_1=0.1$'), ('S11_zero', r'S11 $\sigma_1=0$ (limit on boundary)'),
        ('S6_phi05', r'S6 serial dependence, $\phi=0.5$'), ('S6_phi08', r'S6 serial dependence, $\phi=0.8$'),
        ('S6_phi08_fixed', r'S6, $\phi=0.8$, fixed ranks'), ('S6_phi095', r'S6 serial dependence, $\phi=0.95$'),
        ('S7_space', 'S7 six correlated sites'), ('S7_hetero', 'S7 six sites, heterogeneous errors'),
        ('S8_laplace', 'S8 Laplace log-errors'), ('S9_gumbel', 'S9 log-normal signal'),
        ('S1_u98', r'S1 at $u=0.98$'), ('S10_n96_u95', r'S10 $n=12\,000$, $u=0.95$'), ('S10_n96_u98', r'S10 $n=12\,000$, $u=0.98$')]
rows = []
for k, lab in desc:
    v = S[k]
    rej = f"{100*v['reject_boot']:.1f} ({100*v['mcse_boot']:.1f}) & {100*v['reject_chi2']:.1f}"
    ms = ', '.join(f'{x:.2f}' for x in v['mean_sigma'])
    cov = ', '.join(f'{100*x:.0f}' for x in v['coverage']) if 'coverage' in v else '--'
    covu = ', '.join(f'{100*x:.0f}' for x in TC[k]['coverage_vs_target']) if k in TC else '--'
    rows.append(f"{lab} & {v['R']} & {rej} & ({ms}) & {cov} & {covu}" + r'\\')
out['sim'] = '\n'.join(rows)
json.dump(out, open(os.path.join(ROOT, 'results', 'tables.json'), 'w'), indent=1)
for k, v in out.items(): print('%%', k); print(v)

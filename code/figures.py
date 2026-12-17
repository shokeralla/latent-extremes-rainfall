"""Figures 1-3 from results/application.json (run application.py first)."""
import json, os
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, 'figures'); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888',
                     'axes.labelcolor': '#222', 'xtick.color': '#555', 'ytick.color': '#555'})
C = ['#257de0', '#f47230', '#00b894', '#f2a600']
R = json.load(open(os.path.join(ROOT, 'results', 'application.json')))

# Figure 1: sensitivity bound
vv = np.linspace(0, 0.5, 101); fig, ax = plt.subplots(figsize=(4.2, 3.0))
for c, a in zip(C, [2, 3, 5]):
    ax.plot(vv, np.exp(-a * vv / 2), color=c, lw=2, label=fr'$\alpha={a}$')
ax.set_xlabel(r'Variance of the shared log-error, $v$'); ax.set_ylabel('Bound on $z_T(Z)/z_T(Z^*)$')
ax.set_ylim(0, 1.02); ax.grid(axis='y', color='#e5e5e5', lw=0.6); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_pid.pdf')); plt.close(fig)

# Figure 2: chi(u)
us = sorted(R['chi'], key=float); x = [float(u) for u in us]
names = {'CHIRPS-IMERG': 'CHIRPS–IMERG', 'CHIRPS-PERSIANN': 'CHIRPS–PERSIANN', 'IMERG-PERSIANN': 'IMERG–PERSIANN',
         'CHIRPS-ERA5Land': 'CHIRPS–ERA5-Land', 'ERA5Land-IMERG': 'ERA5-Land–IMERG', 'ERA5Land-PERSIANN': 'ERA5-Land–PERSIANN'}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, grp, title in zip(axs, [['CHIRPS-IMERG', 'CHIRPS-PERSIANN', 'IMERG-PERSIANN'],
                                ['CHIRPS-ERA5Land', 'ERA5Land-IMERG', 'ERA5Land-PERSIANN']],
                          ['Satellite pairs', 'Pairs with ERA5-Land']):
    for c, p in zip(C, grp):
        e = np.array([R['chi'][u][p] for u in us])
        ax.fill_between(x, e[:, 1], e[:, 2], color=c, alpha=0.18, lw=0)
        ax.plot(x, e[:, 0], color=c, lw=2, marker='o', ms=4, label=names[p])
    ax.plot(x, 1 - np.array(x), color='#999', lw=1, ls='--', label='Independence')
    ax.set_title(title, fontsize=9, loc='left'); ax.set_xlabel('Threshold $u$ (within-site quantile)')
    ax.grid(axis='y', color='#e5e5e5', lw=0.6); ax.set_ylim(0, 0.7); ax.legend(frameon=False, fontsize=7.5)
axs[0].set_ylabel(r'$\hat\chi(u)$')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_chi.pdf')); plt.close(fig)

# Figure 3: TTC disagreement scores
ut = sorted(R['ttc'], key=float); lab = ['CHIRPS', 'ERA5-Land', 'IMERG', 'PERSIANN-CDR']
fig, ax = plt.subplots(figsize=(4.4, 3.0))
for k in range(4):
    s = np.array([R['ttc'][u]['sigma'][k] for u in ut]); lo = np.array([R['ttc'][u]['lo'][k] for u in ut])
    hi = np.array([R['ttc'][u]['hi'][k] for u in ut]); xx = np.array([float(u) for u in ut]) + (k - 1.5) * 0.002
    ax.errorbar(xx, s, yerr=[s - lo, hi - s], color=C[k], lw=2, marker='o', ms=5, capsize=0, label=lab[k])
ax.set_xlabel('Threshold $u$'); ax.set_ylabel(r'Disagreement score $\hat\sigma_k(u)$')
ax.grid(axis='y', color='#e5e5e5', lw=0.6); ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_ttc.pdf')); plt.close(fig)
print('figures written')

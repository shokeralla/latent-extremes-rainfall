"""Exact (quadrature) ratio of annual return levels z_T(max ZE)/z_T(max Z), m iid days per season,
versus the asymptotic limit (E E^alpha)^(1/alpha)."""
import numpy as np
from scipy import stats, optimize
m = 122; Ts = [10, 20, 50, 100, 500, 1000]
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(80); gh_w = gh_w/gh_w.sum()
signals = {
  'Frechet a=3':        (stats.invweibull(3), 3.0),
  'GPD xi=0.2 (a=5)':   (stats.genpareto(0.2), 5.0),
  '|t_4| (a=4)':        (stats.halfcauchy if False else stats.t(4), 4.0),
  'lognormal s=1 (Gumbel)': (stats.lognorm(1.0), None),
}
def errors(v):
    return {f'lognormal v={v}': (np.exp(np.sqrt(v)*gh_x), gh_w),
            f'two-point m=2 v={v}': (np.exp(np.array([2.0, -2*(v/(4+v))/(1-v/(4+v))])), np.array([v/(4+v), 1-v/(4+v)]))}
def sf(dist, x):
    if dist.dist.name == 't': return 2*dist.sf(x)       # |t|
    return dist.sf(x)
def q_daily(dist, pexc, E=None, w=None):
    f = (lambda x: sf(dist, x)) if E is None else (lambda x: np.sum(w*sf(dist, x/E)))
    return optimize.brentq(lambda lx: np.log(f(np.exp(lx))) - np.log(pexc), -20, 60)
for sname, (dist, a) in signals.items():
    for v in (0.05, 0.2):
        for ename, (E, w) in errors(v).items():
            row = []
            for T in Ts:
                p = 1 - (1 - 1/T)**(1/m)
                row.append(np.exp(q_daily(dist, p, E, w) - q_daily(dist, p)))
            lim = (np.sum(w*E**a))**(1/a) if a else np.inf
            print(f"{sname:24s} {ename:22s} " + " ".join(f"{r:6.3f}" for r in row) + f" | limit {lim:.3f}")

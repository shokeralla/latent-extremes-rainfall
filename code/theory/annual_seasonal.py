import numpy as np
from scipy import stats, optimize
m=122; Ts=[10,20,50,100,500,1000]
x,w=np.polynomial.hermite_e.hermegauss(80); w=w/w.sum()
for name,dist,a in [('Frechet a=3',stats.invweibull(3),3.),('GPD xi=0.2',stats.genpareto(0.2),5.)]:
    for v in (0.05,0.2):
        E=np.exp(np.sqrt(v)*x)
        def q(T,shared):
            tgt=1/T
            if shared: f=lambda lx: np.log(np.sum(w*(1-dist.cdf(np.exp(lx)/E)**m)))-np.log(tgt)
            else: f=lambda lx: np.log(1-dist.cdf(np.exp(lx))**m)-np.log(tgt)
            return optimize.brentq(f,-10,40)
        r=[np.exp(q(T,True)-q(T,False)) for T in Ts]
        print(f"{name:12s} season-constant lognormal v={v}: "+" ".join(f"{t:6.3f}" for t in r)+f" | limit {np.exp(a*v/2):.3f}")

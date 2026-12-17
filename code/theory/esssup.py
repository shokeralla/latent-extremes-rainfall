import numpy as np
from scipy import stats, optimize
# Z lognormal (rapidly varying tail), bounded shared error with ess sup B: ratio -> B
Z = stats.lognorm(1.0)
cases = {'log E ~ U(-0.3,0.3), B=1.35': (np.exp(np.linspace(-0.3,0.3,2001)), None),
         'two-point, B=e^0.5':          (np.exp(np.array([0.5,-0.5*0.2/0.8])), np.array([0.2,0.8]))}
for name,(E,w) in cases.items():
    w = np.full(len(E),1/len(E)) if w is None else w
    out=[]
    for T in [1e2,1e3,1e4,1e6,1e9,1e15]:
        f=lambda lx: np.log(np.sum(w*Z.sf(np.exp(lx)/E)))+np.log(T)
        q=optimize.brentq(f,-5,60); out.append(np.exp(q)/Z.isf(1/T))
    print(f"{name:30s}", " ".join(f"{r:.3f}" for r in out), "| B =", round(E.max(),3))
# boundary case check: exact Pareto alpha=3, Laplace(rate 3) log-errors, chi(u) vs bound 5/(2 alpha y(u))
rng=np.random.default_rng(3); N=4_000_000; a=3
S=rng.exponential(1/a,N); e1=rng.laplace(0,1/a,N); e2=rng.laplace(0,1/a,N)
L1,L2=S+e1,S+e2
for u in (0.95,0.99,0.999,0.9999):
    y1,y2=np.quantile(L1,u),np.quantile(L2,u); c=((L1>y1)&(L2>y2)).mean()/(1-u)
    print(f"u={u}: chi(u)={c:.3f}, bound 5/(2 a y)={5/(2*a*y1):.3f}")

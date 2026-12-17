import numpy as np
from scipy.stats import norm
rng = np.random.default_rng(11); N = 4_000_000; a = 3.0
Z = (-np.log(rng.uniform(size=N)))**(-1/a)            # Frechet(3)
def chi(Y1, Y2, u):
    q1, q2 = np.quantile(Y1, u), np.quantile(Y2, u); m = Y1 > q1; return (Y2[m] > q2).mean()
def report(name, Y1, Y2, lim):
    print(f"{name:42s}", [round(chi(Y1, Y2, u), 3) for u in (0.99, 0.999, 0.9999)], " limit:", lim)
b = np.array([1.0, 1.2]); p = a/b
for rho in (0.0, 0.6):
    tau = np.array([0.3, 0.5]); C = np.array([[tau[0]**2, rho*tau[0]*tau[1]], [rho*tau[0]*tau[1], tau[1]**2]])
    e = rng.multivariate_normal([0, 0], C, size=N)
    sk, sl = p*tau; s = np.sqrt(sk**2 + sl**2 - 2*rho*sk*sl)
    report(f"lognormal errors, rho={rho}", Z**b[0]*np.exp(e[:, 0]), 2.0*Z**b[1]*np.exp(e[:, 1]), round(2*norm.cdf(-s/2), 3))
# Laplace log-errors, signal dominated (gamma_k = 1/scale > p_k)
sc = np.array([0.2, 0.25]); e = rng.laplace(0, sc, size=(N, 2))
R = np.exp(p*e) / np.exp(p*e).mean(0)
report("Laplace errors, gamma>p (signal-dominated)", Z**b[0]*np.exp(e[:, 0]), Z**b[1]*np.exp(e[:, 1]), round(np.minimum(R[:, 0], R[:, 1]).mean(), 3))
# error dominated in product 1: Laplace scale 0.5 -> gamma=2 < p=3
e1 = rng.laplace(0, 0.5, N); e2 = rng.normal(0, 0.3, N)
report("product 1 error-dominated (gamma=2<p=3)", Z*np.exp(e1), Z**1.2*np.exp(e2), 0)

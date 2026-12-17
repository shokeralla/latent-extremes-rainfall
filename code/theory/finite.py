import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
rng = np.random.default_rng(2026)
n, R = 3000, 1000          # about 24 rainy seasons of daily data at one site; 1000 replicates

def stats(Y1, Y2):
    out = []
    for u in (0.95, 0.98):
        q1, q2 = np.quantile(Y1, u), np.quantile(Y2, u)
        a = Y1 > q1; pj = np.mean(a & (Y2 > q2))
        out.append((Y2[a] > q2).mean())
    q1, q2 = np.quantile(Y1, .95), np.quantile(Y2, .95)
    pj = np.mean((Y1 > q1) & (Y2 > q2))
    out.append(2 * np.log(0.05) / np.log(pj) - 1 if pj > 0 else np.nan)
    return out

# case A: signal-dominated, lognormal errors tuned so that true chi = 0.30
alpha, b1, b2 = 3.0, 1.0, 1.0
s_target = brentq(lambda s: 2*norm.cdf(-s/2) - 0.30, 0.01, 10)
tau = s_target / np.sqrt(2) / (alpha / b1)
def caseA():
    A = 1/rng.uniform(size=n)
    return A**(1/alpha)*np.exp(tau*rng.standard_normal(n)), A**(1/alpha)*np.exp(tau*rng.standard_normal(n))
def caseB():   # error-dominated: Laplace errors with gamma = 1.5 < p = 3
    A = 1/rng.uniform(size=n)
    return (A**(1/alpha)*np.exp(rng.laplace(0, 1/1.5, n)), A**(1/alpha)*np.exp(rng.laplace(0, 1/1.5, n)))
def caseC():   # boundary in both products: gamma = p = 3
    A = 1/rng.uniform(size=n)
    return (A**(1/alpha)*np.exp(rng.laplace(0, 1/3, n)), A**(1/alpha)*np.exp(rng.laplace(0, 1/3, n)))
def caseG():   # Gumbel-domain latent: log Z normal, log-scale correlation 0.7
    z = rng.standard_normal(n); c = np.sqrt(1/0.7 - 1)
    return z + c*rng.standard_normal(n), z + c*rng.standard_normal(n)

print(f"n={n}, {R} replicates; mean [2.5%, 97.5%]")
print(f"{'case (true chi)':34s} {'chi(0.95)':>22s} {'chi(0.98)':>22s} {'chibar(0.95)':>22s}")
for name, f in (("A signal-dominated (0.30)", caseA), ("B error-dominated (0)", caseB),
                ("C boundary (0)", caseC), ("G Gumbel domain (0)", caseG)):
    S = np.array([stats(*f()) for _ in range(R)])
    cells = [f"{np.nanmean(S[:,j]):.2f} [{np.nanquantile(S[:,j],.025):.2f},{np.nanquantile(S[:,j],.975):.2f}]" for j in range(3)]
    print(f"{name:34s} " + " ".join(f"{c:>22s}" for c in cells))
print("independence reference: chi(0.95)=0.05, chi(0.98)=0.02")

import numpy as np
rng = np.random.default_rng(31)
N = 6_000_000
alpha = 3.0
Z = (-np.log(rng.uniform(size=N))) ** (-1/alpha)          # Frechet(alpha)

def rl(x, T):  # empirical return level for "annual" draws
    return np.quantile(x, 1 - 1/T)

print("A) return level ratio z_T(ZE)/z_T(Z) vs (E[E^alpha])^(1/alpha)")
# lognormal common error with E[log E]=0, Var(log E)=v
for v in (0.05, 0.2):
    E = np.exp(np.sqrt(v) * rng.standard_normal(N))
    th = np.exp(alpha * v / 2)          # (E[E^a])^(1/a) = exp(a v /2)
    print(f"  lognormal v={v}: " + ", ".join(f"T={T}: {rl(Z*E,T)/rl(Z,T):.3f}" for T in (100, 1000, 10000)),
          f"| theory {th:.3f}")
# two-point E: mean log 0, Var(log E) = v fixed, but E[E^alpha] grows with m
v = 0.2
for m in (1.0, 2.0, 3.0):
    p = v / (m**2 + v)                       # P(log E = m); other value -p m/(1-p)
    a = -p * m / (1 - p)
    var = p * m**2 + (1 - p) * a**2
    lE = np.where(rng.uniform(size=N) < p, m, a)
    th = (p * np.exp(alpha*m) + (1-p) * np.exp(alpha*a)) ** (1/alpha)
    print(f"  two-point m={m}: Var(logE)={var:.3f}, mean={p*m+(1-p)*a:+.3f} | "
          + ", ".join(f"T={T}: {rl(Z*np.exp(lE),T)/rl(Z,T):.3f}" for T in (100, 1000, 10000)) + f" | theory {th:.3f}")

print("\nB) shared heavy-tailed error Q, light-tailed (lognormal) signal: products asymptotically dependent")
from scipy.stats import norm
Q = (-np.log(rng.uniform(size=N))) ** (-1/2.5)            # Frechet(2.5) shared error
lz = 0.6*rng.standard_normal(N)                            # light-tailed signal (log-normal)
u1, u2 = 0.3*rng.standard_normal(N), 0.4*rng.standard_normal(N)
Y1 = np.exp(1.0*lz + u1) * Q
Y2 = np.exp(0.8*lz + u2) * Q
# Prop 1 with Q as the heavy-tailed factor: W_k = exp(b_k lz + u_k) jointly lognormal (correlated)
sk = 2.5*np.sqrt(1.0**2*0.36 + 0.09); sl = 2.5*np.sqrt(0.8**2*0.36 + 0.16)
rho = (1.0*0.8*0.36) / np.sqrt((0.36+0.09)*(0.8**2*0.36+0.16))
s = np.sqrt(sk**2 + sl**2 - 2*rho*sk*sl)
def chi(Y1, Y2, u):
    q1, q2 = np.quantile(Y1, u), np.quantile(Y2, u); a = Y1 > q1; return (Y2[a] > q2).mean()
print("  chi(u):", [round(chi(Y1, Y2, u), 3) for u in (0.99, 0.999, 0.9999)], " Prop.1 closed form:", round(2*norm.cdf(-s/2), 3))
Y1n, Y2n = np.exp(1.0*lz + u1), np.exp(0.8*lz + u2)
print("  without Q (same signal): chi(u):", [round(chi(Y1n, Y2n, u), 3) for u in (0.99, 0.999, 0.9999)], " limit 0")

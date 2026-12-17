"""Proposition 2: exact marginal and joint exceedance probabilities in the Pareto-Laplace boundary case."""
import numpy as np
rng = np.random.default_rng(9); N = 20_000_000; a = 1.0
S = rng.exponential(1 / a, N); e1 = rng.laplace(0, 1 / a, N); e2 = rng.laplace(0, 1 / a, N)
for y in (2, 4, 6):
    m = ((S + e1) > y).mean(); j = (((S + e1) > y) & ((S + e2) > y)).mean()
    print(y, 'marginal', round(m, 6), 'exact', round((a * y / 2 + .75) * np.exp(-a * y), 6),
          'joint', round(j, 6), 'exact', round(5 / 6 * np.exp(-a * y) - .25 * np.exp(-2 * a * y), 6))

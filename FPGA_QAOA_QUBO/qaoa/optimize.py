"""
Angle optimization shared by both simulators.

theta = [gamma_1..gamma_p, beta_1..beta_p], same layout as the notebook.
"""

from typing import Callable

import numpy as np
from scipy.optimize import minimize


def optimize_angles(energy_fn: Callable[[np.ndarray, np.ndarray], float], p: int,
                    theta0=None, maxiter: int = 200, method: str = "Nelder-Mead"):
    """Minimize energy_fn(gammas, betas) over 2p angles. Returns the scipy result."""
    if theta0 is None:
        theta0 = np.concatenate([np.full(p, 0.5), np.full(p, 0.5)])

    def f(theta):
        return energy_fn(theta[:p], theta[p:])

    return minimize(f, np.asarray(theta0, dtype=float), method=method,
                    options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-6})


def optimize_layerwise(energy_fn, p_max: int, maxiter: int = 200, n_starts: int = 4, seed: int = 0):
    """
    Grow depth one layer at a time, seeding depth p+1 from the best depth-p
    angles with the new layer copied from the last one (notebook cell 55's
    warm start). Depth 1 uses a few random restarts.

    Returns a list of scipy results, one per depth.
    """
    rng = np.random.default_rng(seed)
    results = []

    best = None
    for _ in range(n_starts):
        theta0 = np.concatenate([rng.uniform(0.0, np.pi, 1), rng.uniform(0.0, np.pi / 2, 1)])
        r = optimize_angles(energy_fn, 1, theta0, maxiter)
        if best is None or r.fun < best.fun:
            best = r
    results.append(best)

    for p in range(2, p_max + 1):
        g, b = best.x[:p - 1], best.x[p - 1:]
        theta0 = np.concatenate([g, g[-1:], b, b[-1:]])
        best = optimize_angles(energy_fn, p, theta0, maxiter)
        results.append(best)

    return results

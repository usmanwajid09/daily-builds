"""Demo: differential evolution on sphere and Rastrigin (5-D).

Rastrigin has ~10^5 local minima in [-5.12, 5.12]^5, so a random
search barely scratches it, while DE should get within a whisker of
the global minimum 0.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from differential_evolution.model import (
    differential_evolution,
    rastrigin,
    sphere,
)


def random_search(func, bounds, nfev, seed=0):
    """Best value found by uniform random sampling (baseline)."""
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    best = np.inf
    for _ in range(nfev):
        x = lo + rng.random(len(bounds)) * (hi - lo)
        best = min(best, func(x))
    return best


def main():
    bounds = [(-5.12, 5.12)] * 5
    print("Sphere (5-D), bounds [-5.12, 5.12]^5, global minimum 0:")
    res = differential_evolution(sphere, bounds, pop_size=15,
                                 max_iter=200, seed=0)
    print(f"  DE best: {res['fun']:.3e} at "
          f"{np.array2string(res['x'], precision=3, separator=', ')}")
    print(f"  generations: {res['niter']}, function evaluations: {res['nfev']}")

    print("Rastrigin (5-D), bounds [-5.12, 5.12]^5, global minimum 0:")
    res = differential_evolution(rastrigin, bounds, pop_size=15,
                                 max_iter=300, seed=0)
    print(f"  DE best: {res['fun']:.6f} at "
          f"{np.array2string(res['x'], precision=3, separator=', ')}")
    print(f"  generations: {res['niter']}, function evaluations: {res['nfev']}")
    print(f"  first generation best: {res['history'][0]:.3f}, "
          f"final best (after polish): {res['fun']:.6f}")
    base = random_search(rastrigin, bounds, res["nfev"], seed=0)
    print(f"  random search with the same {res['nfev']} evaluations: {base:.3f}")


if __name__ == "__main__":
    main()

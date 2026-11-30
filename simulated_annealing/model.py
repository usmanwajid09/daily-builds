"""Simulated annealing: global optimisation by controlled random search.

A candidate solution is perturbed, accepted if it improves the objective,
and accepted with probability ``exp(-delta / T)`` if it is worse, so the
search can escape local minima while hot and settles as the temperature
cools geometrically. Includes the classic sphere and Rastrigin benchmarks.
"""

import numpy as np


def sphere(x):
    """Sum of squares; global minimum 0 at the origin."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("sphere expects a non-empty 1-D array")
    return float(np.sum(x ** 2))


def rastrigin(x):
    """Rastrigin function; global minimum 0 at the origin, many local minima."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("rastrigin expects a non-empty 1-D array")
    return float(10.0 * x.size + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x)))


def _validate_bounds(bounds, dim=None):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("bounds must be a sequence of (low, high) pairs")
    if bounds.shape[0] == 0:
        raise ValueError("bounds must contain at least one dimension")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("each bound needs low < high")
    if dim is not None and bounds.shape[0] != dim:
        raise ValueError(f"bounds have {bounds.shape[0]} dims but dim={dim}")
    return bounds


def simulated_annealing(func, bounds, iterations=20000, temp0=10.0,
                        cooling_rate=0.9995, min_temp=1e-4, step_size=0.5,
                        seed=None, x0=None):
    """Minimise ``func`` over ``bounds`` with simulated annealing.

    Parameters
    ----------
    func : callable mapping a 1-D array to a float.
    bounds : sequence of (low, high) pairs, one per dimension.
    iterations : number of proposed moves (positive int).
    temp0 : starting temperature (positive).
    cooling_rate : per-step temperature multiplier in (0, 1).
    min_temp : temperature floor; the run stops cooling below this.
    step_size : scale of the Gaussian proposal at the starting
        temperature, as a fraction of the bound width in each dimension.
        The proposal shrinks in proportion to the temperature as the
        run cools, so the search fine-tunes near the optimum.
    seed : random seed for reproducibility.
    x0 : optional starting point inside ``bounds``.

    Returns a dict with ``x`` (best point), ``fun`` (best value),
    ``history`` (best value after each iteration) and ``n_evaluations``.
    """
    if not callable(func):
        raise TypeError("func must be callable")
    bounds = _validate_bounds(bounds)
    dim = bounds.shape[0]
    if not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("iterations must be a positive integer")
    if temp0 <= 0:
        raise ValueError("temp0 must be positive")
    if not 0 < cooling_rate < 1:
        raise ValueError("cooling_rate must be in (0, 1)")
    if min_temp <= 0 or min_temp >= temp0:
        raise ValueError("min_temp must be positive and smaller than temp0")
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    rng = np.random.default_rng(seed)
    widths = bounds[:, 1] - bounds[:, 0]
    if x0 is None:
        current = bounds[:, 0] + rng.random(dim) * widths
    else:
        current = np.asarray(x0, dtype=float)
        if current.shape != (dim,):
            raise ValueError(f"x0 must have shape ({dim},)")
        if np.any(current < bounds[:, 0]) or np.any(current > bounds[:, 1]):
            raise ValueError("x0 must lie inside bounds")
    current_value = float(func(current))
    if not np.isfinite(current_value):
        raise ValueError("func returned a non-finite value at the start point")

    best, best_value = current.copy(), current_value
    history = np.empty(iterations)
    temperature = temp0
    n_evaluations = 1
    for i in range(iterations):
        # Shrink the proposal as the system cools so the search can
        # fine-tune around the optimum instead of jumping past it.
        scale = step_size * widths * (temperature / temp0)
        candidate = current + rng.normal(0.0, scale)
        candidate = np.clip(candidate, bounds[:, 0], bounds[:, 1])
        value = float(func(candidate))
        n_evaluations += 1
        if not np.isfinite(value):
            raise ValueError("func returned a non-finite value")
        delta = value - current_value
        if delta <= 0 or rng.random() < np.exp(-delta / max(temperature, 1e-12)):
            current, current_value = candidate, value
            if value < best_value:
                best, best_value = candidate.copy(), value
        history[i] = best_value
        temperature = max(min_temp, temperature * cooling_rate)
    return {"x": best, "fun": best_value, "history": history,
            "n_evaluations": n_evaluations}

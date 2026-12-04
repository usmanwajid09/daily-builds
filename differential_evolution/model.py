"""Differential evolution optimiser (numpy only).

Differential evolution (Storn & Price, 1997) is a population-based,
derivative-free global optimiser: each generation, trial vectors are
built by mutating the difference of two random population members
(DE/rand/1/bin) and crossed with a target vector, and the better of
target and trial survives. It handles multimodal, non-convex problems
where gradient methods get stuck.
"""

import numpy as np

__all__ = [
    "sphere",
    "rastrigin",
    "ackley",
    "differential_evolution",
]


def sphere(x):
    """Sphere function: sum(x_i^2). Global minimum 0 at the origin."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"sphere expects a 1-D vector, got shape {x.shape}")
    return float(np.sum(x ** 2))


def rastrigin(x):
    """Rastrigin function: 10*d + sum(x_i^2 - 10*cos(2*pi*x_i)).

    Highly multimodal; global minimum 0 at the origin.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"rastrigin expects a 1-D vector, got shape {x.shape}")
    return float(10.0 * x.size + np.sum(x ** 2 - 10.0 * np.cos(2 * np.pi * x)))


def ackley(x):
    """Ackley function. Global minimum 0 at the origin."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"ackley expects a 1-D vector, got shape {x.shape}")
    d = x.size
    sum_sq = np.sum(x ** 2)
    sum_cos = np.sum(np.cos(2 * np.pi * x))
    return float(-20.0 * np.exp(-0.2 * np.sqrt(sum_sq / d))
                 - np.exp(sum_cos / d) + 20.0 + np.e)


def differential_evolution(func, bounds, pop_size=15, max_iter=200,
                           F=0.5, CR=0.9, seed=0, tol=1e-10,
                           polish=True):
    """Minimise ``func`` over a box with DE/rand/1/bin.

    Parameters
    ----------
    func : callable
        Takes a 1-D array, returns a finite float.
    bounds : sequence of (low, high) pairs, one per dimension.
    pop_size : int
        Population multiplier: actual population is ``pop_size * d``.
    max_iter : int
        Maximum generations.
    F : float
        Mutation scale in (0, 2].
    CR : float
        Crossover probability in [0, 1].
    seed : int
        Random seed.
    tol : float
        Stop early if the population's function values spread below
        this (set 0 to disable).
    polish : bool
        If True, run a short coordinate-refinement pass on the best
        point after the main loop.

    Returns a dict with keys ``x`` (best point), ``fun`` (best value),
    ``nfev`` (function evaluations), ``niter`` (generations run),
    ``history`` (best value per generation, including the initial one)
    and ``success`` (whether the run reached ``tol`` spread).
    """
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError(
            f"bounds must be a sequence of (low, high) pairs, got shape "
            f"{bounds.shape}")
    if bounds.shape[0] == 0:
        raise ValueError("bounds must contain at least one dimension")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError(
            f"each bound needs low < high, got {bounds.tolist()}")
    if not isinstance(pop_size, int) or pop_size < 5:
        raise ValueError(f"pop_size must be an int >= 5, got {pop_size!r}")
    if not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive int, got {max_iter!r}")
    if not 0.0 < F <= 2.0:
        raise ValueError(f"F must be in (0, 2], got {F!r}")
    if not 0.0 <= CR <= 1.0:
        raise ValueError(f"CR must be in [0, 1], got {CR!r}")
    if tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol!r}")
    if not callable(func):
        raise ValueError("func must be callable")

    rng = np.random.default_rng(seed)
    d = bounds.shape[0]
    lo, hi = bounds[:, 0], bounds[:, 1]
    n_pop = pop_size * d
    pop = lo + rng.random((n_pop, d)) * (hi - lo)
    fitness = np.array([float(func(x)) for x in pop])
    if not np.all(np.isfinite(fitness)):
        raise ValueError("func returned a non-finite value on the initial population")
    nfev = n_pop
    history = [float(fitness.min())]
    niter = 0
    success = False

    for gen in range(max_iter):
        niter = gen + 1
        for i in range(n_pop):
            idxs = [j for j in range(n_pop) if j != i]
            r1, r2, r3 = rng.choice(idxs, size=3, replace=False)
            mutant = pop[r1] + F * (pop[r2] - pop[r3])
            cross = rng.random(d) < CR
            cross[rng.integers(d)] = True  # at least one mutant component
            trial = np.where(cross, mutant, pop[i])
            trial = np.clip(trial, lo, hi)
            f_trial = float(func(trial))
            if not np.isfinite(f_trial):
                raise ValueError("func returned a non-finite value")
            nfev += 1
            if f_trial < fitness[i]:
                pop[i] = trial
                fitness[i] = f_trial
        history.append(float(fitness.min()))
        if tol > 0 and fitness.max() - fitness.min() < tol:
            success = True
            break

    best = int(np.argmin(fitness))
    x_best = pop[best].copy()
    f_best = float(fitness[best])
    if polish:
        x_best, f_best, extra = _polish(func, x_best, f_best, lo, hi)
        nfev += extra
    return {
        "x": x_best,
        "fun": f_best,
        "nfev": nfev,
        "niter": niter,
        "history": history,
        "success": success,
    }


def _polish(func, x, f, lo, hi, steps=60):
    """Coordinate refinement: shrink steps while any move improves."""
    x = x.copy()
    span = hi - lo
    step = 0.1 * span
    nfev = 0
    for _ in range(steps):
        improved = False
        for j in range(len(x)):
            for sign in (+1, -1):
                cand = x.copy()
                cand[j] = np.clip(cand[j] + sign * step[j], lo[j], hi[j])
                f_cand = float(func(cand))
                nfev += 1
                if f_cand < f:
                    x, f = cand, f_cand
                    improved = True
                    break
        if not improved:
            step *= 0.5
            if np.all(step < 1e-12 * span):
                break
    return x, f, nfev

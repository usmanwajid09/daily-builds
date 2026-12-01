"""Bayesian optimisation with a Gaussian-process surrogate, from scratch.

A Gaussian process (GP) with an RBF (squared-exponential) kernel models
the unknown objective ``f`` from the points observed so far, giving both
a predicted mean and an uncertainty (standard deviation) at any new
point. The Expected Improvement (EI) acquisition function then scores
candidate points by how much they are expected to beat the best value
seen so far, balancing exploitation (high predicted mean) against
exploration (high uncertainty). Each round observes ``f`` at the
best-scoring candidate and refits the GP.

Only numpy is used: the kernel, the Cholesky-based GP posterior, the
normal CDF/PDF for EI, and the candidate search are all implemented
here.
"""

import numpy as np

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _norm_pdf(z):
    return np.exp(-0.5 * z ** 2) / _SQRT_2PI


def _norm_cdf(z):
    # Numerically stable normal CDF via erf (math.erf is vectorised here
    # with np.vectorize-free formula using np.erf is unavailable, so use
    # the Abramowitz-Stegun-free exact route through math.erf on arrays).
    from math import erf

    erf_vec = np.vectorize(erf)
    return 0.5 * (1.0 + erf_vec(z / np.sqrt(2.0)))


def rbf_kernel(x1, x2, length_scale=1.0, signal_variance=1.0):
    """Squared-exponential kernel between 1-D point sets ``x1``, ``x2``."""
    x1 = np.asarray(x1, dtype=float).reshape(-1, 1)
    x2 = np.asarray(x2, dtype=float).reshape(-1, 1)
    if length_scale <= 0:
        raise ValueError("length_scale must be positive")
    if signal_variance <= 0:
        raise ValueError("signal_variance must be positive")
    sq_dist = (x1 - x2.T) ** 2
    return signal_variance ** 2 * np.exp(-0.5 * sq_dist / length_scale ** 2)


class GaussianProcess:
    """Exact GP regression with an RBF kernel (1-D inputs)."""

    def __init__(self, length_scale=1.0, signal_variance=1.0, noise_variance=1e-6):
        if length_scale <= 0:
            raise ValueError("length_scale must be positive")
        if signal_variance <= 0:
            raise ValueError("signal_variance must be positive")
        if noise_variance < 0:
            raise ValueError("noise_variance must be non-negative")
        self.length_scale = float(length_scale)
        self.signal_variance = float(signal_variance)
        self.noise_variance = float(noise_variance)
        self._x_train = None
        self._alpha = None
        self._chol = None

    def fit(self, x_train, y_train):
        """Condition the GP on observations ``(x_train, y_train)``."""
        x_train = np.asarray(x_train, dtype=float).reshape(-1)
        y_train = np.asarray(y_train, dtype=float).reshape(-1)
        if x_train.shape[0] != y_train.shape[0]:
            raise ValueError("x_train and y_train must have the same length")
        if x_train.shape[0] == 0:
            raise ValueError("need at least one training point")
        if not np.all(np.isfinite(x_train)) or not np.all(np.isfinite(y_train)):
            raise ValueError("training data must be finite")
        kernel = rbf_kernel(x_train, x_train, self.length_scale, self.signal_variance)
        kernel += (self.noise_variance + 1e-10) * np.eye(len(x_train))
        try:
            chol = np.linalg.cholesky(kernel)
        except np.linalg.LinAlgError:
            raise ValueError("kernel matrix is not positive definite; "
                             "increase noise_variance")
        self._chol = chol
        self._x_train = x_train
        # alpha = K^-1 y, solved via the Cholesky factor.
        self._alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y_train))
        return self

    def predict(self, x_new):
        """Posterior mean and std at ``x_new``. Returns (mean, std) arrays."""
        if self._x_train is None:
            raise RuntimeError("fit() must be called before predict()")
        x_new = np.asarray(x_new, dtype=float).reshape(-1)
        if not np.all(np.isfinite(x_new)):
            raise ValueError("prediction points must be finite")
        k_star = rbf_kernel(self._x_train, x_new,
                            self.length_scale, self.signal_variance)
        mean = k_star.T @ self._alpha
        # var = k(x, x) - k_*^T K^-1 k_*, via the Cholesky factor.
        v = np.linalg.solve(self._chol, k_star)
        var = self.signal_variance ** 2 - np.sum(v ** 2, axis=0)
        var = np.maximum(var, 0.0)
        return mean, np.sqrt(var)


def expected_improvement(x_candidates, gp, best_observed, xi=0.01):
    """Expected Improvement of each candidate point over ``best_observed``.

    ``xi`` trades exploration for exploitation: larger values favour
    points with high uncertainty.
    """
    if xi < 0:
        raise ValueError("xi must be non-negative")
    mean, std = gp.predict(x_candidates)
    improvement = mean - best_observed - xi
    ei = np.zeros_like(mean)
    mask = std > 0
    z = np.zeros_like(mean)
    z[mask] = improvement[mask] / std[mask]
    ei[mask] = (improvement[mask] * _norm_cdf(z[mask])
                + std[mask] * _norm_pdf(z[mask]))
    return np.maximum(ei, 0.0)


class BayesianOptimizer:
    """Maximise a 1-D function on [low, high] with GP + Expected Improvement."""

    def __init__(self, func, low, high, length_scale=1.0, signal_variance=1.0,
                 noise_variance=1e-6, xi=0.01, n_candidates=401, seed=None):
        if not callable(func):
            raise TypeError("func must be callable")
        if not low < high:
            raise ValueError("need low < high")
        if n_candidates < 2:
            raise ValueError("n_candidates must be at least 2")
        self.func = func
        self.low = float(low)
        self.high = float(high)
        self.xi = float(xi)
        self.candidates = np.linspace(self.low, self.high, n_candidates)
        self.gp = GaussianProcess(length_scale=length_scale,
                                  signal_variance=signal_variance,
                                  noise_variance=noise_variance)
        self.rng = np.random.default_rng(seed)
        self.x_observed = []
        self.y_observed = []

    @property
    def best_x(self):
        if not self.y_observed:
            raise RuntimeError("no observations yet")
        return float(self.x_observed[int(np.argmax(self.y_observed))])

    @property
    def best_y(self):
        if not self.y_observed:
            raise RuntimeError("no observations yet")
        return float(np.max(self.y_observed))

    def observe(self, x):
        """Evaluate ``func`` at ``x`` and add the result to the observations."""
        x = float(x)
        if not self.low <= x <= self.high:
            raise ValueError(f"x={x} is outside [{self.low}, {self.high}]")
        y = float(self.func(x))
        if not np.isfinite(y):
            raise ValueError(f"func returned non-finite value {y} at x={x}")
        self.x_observed.append(x)
        self.y_observed.append(y)
        return y

    def suggest(self):
        """Next point to evaluate: the candidate maximising EI."""
        if not self.x_observed:
            raise RuntimeError("observe at least one point before suggesting")
        self.gp.fit(np.array(self.x_observed), np.array(self.y_observed))
        ei = expected_improvement(self.candidates, self.gp, self.best_y, xi=self.xi)
        return float(self.candidates[int(np.argmax(ei))])

    def optimise(self, n_init=5, n_iterations=15):
        """Random initial points, then ``n_iterations`` EI-guided points.

        Returns (best_x, best_y). Every evaluated point is recorded in
        ``x_observed`` / ``y_observed``.
        """
        if not isinstance(n_init, int) or n_init <= 0:
            raise ValueError("n_init must be a positive integer")
        if not isinstance(n_iterations, int) or n_iterations < 0:
            raise ValueError("n_iterations must be a non-negative integer")
        for x in self.rng.uniform(self.low, self.high, size=n_init):
            self.observe(float(x))
        for _ in range(n_iterations):
            self.observe(self.suggest())
        return self.best_x, self.best_y


def random_search(func, low, high, n_evaluations, seed=None):
    """Baseline: evaluate ``func`` at ``n_evaluations`` uniform random points."""
    if not callable(func):
        raise TypeError("func must be callable")
    if not low < high:
        raise ValueError("need low < high")
    if not isinstance(n_evaluations, int) or n_evaluations <= 0:
        raise ValueError("n_evaluations must be a positive integer")
    rng = np.random.default_rng(seed)
    xs = rng.uniform(low, high, size=n_evaluations)
    ys = np.array([float(func(x)) for x in xs])
    best = int(np.argmax(ys))
    return float(xs[best]), float(ys[best])

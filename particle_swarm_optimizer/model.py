"""Particle swarm optimisation (PSO) for continuous functions.

A swarm of particles flies through the search space. Each particle's
velocity blends three pulls: its own inertia, the pull toward the best
point it has personally seen, and the pull toward the best point any
particle has seen. Velocities are clamped so the swarm explores without
exploding out of bounds.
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


def _validate_bounds(bounds):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("bounds must be a sequence of (low, high) pairs")
    if bounds.shape[0] == 0:
        raise ValueError("bounds must contain at least one dimension")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("each bound needs low < high")
    return bounds


class ParticleSwarmOptimizer:
    """Standard PSO with inertia weight and velocity clamping."""

    def __init__(self, func, bounds, n_particles=30, inertia=0.7,
                 cognitive=1.5, social=1.5, max_velocity=None, seed=None):
        if not callable(func):
            raise TypeError("func must be callable")
        self.func = func
        self.bounds = _validate_bounds(bounds)
        self.dim = self.bounds.shape[0]
        if not isinstance(n_particles, int) or n_particles <= 0:
            raise ValueError("n_particles must be a positive integer")
        if inertia < 0:
            raise ValueError("inertia must be non-negative")
        if cognitive < 0 or social < 0:
            raise ValueError("cognitive and social coefficients must be non-negative")
        if max_velocity is not None and max_velocity <= 0:
            raise ValueError("max_velocity must be positive")
        self.n_particles = n_particles
        self.inertia = float(inertia)
        self.cognitive = float(cognitive)
        self.social = float(social)
        self.rng = np.random.default_rng(seed)
        widths = self.bounds[:, 1] - self.bounds[:, 0]
        self.max_velocity = (0.2 * widths if max_velocity is None
                             else np.full(self.dim, float(max_velocity)))
        self.positions = None
        self.velocities = None
        self.personal_best = None
        self.personal_best_values = None
        self.global_best = None
        self.global_best_value = np.inf
        self.history = []

    def _evaluate(self, positions):
        values = np.empty(positions.shape[0])
        for i, x in enumerate(positions):
            value = float(self.func(x))
            if not np.isfinite(value):
                raise ValueError("func returned a non-finite value")
            values[i] = value
        return values

    def initialise(self):
        """Scatter particles uniformly in bounds with small random velocities."""
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        self.positions = lo + self.rng.random((self.n_particles, self.dim)) * (hi - lo)
        self.velocities = self.rng.uniform(-self.max_velocity, self.max_velocity,
                                           size=(self.n_particles, self.dim))
        values = self._evaluate(self.positions)
        self.personal_best = self.positions.copy()
        self.personal_best_values = values.copy()
        best_idx = int(np.argmin(values))
        self.global_best = self.positions[best_idx].copy()
        self.global_best_value = float(values[best_idx])
        self.history = [self.global_best_value]
        return self

    def step(self):
        """One swarm update: move every particle, refresh bests."""
        if self.positions is None:
            raise RuntimeError("call initialise() before step()")
        r1 = self.rng.random((self.n_particles, self.dim))
        r2 = self.rng.random((self.n_particles, self.dim))
        cognitive_pull = self.cognitive * r1 * (self.personal_best - self.positions)
        social_pull = self.social * r2 * (self.global_best - self.positions)
        self.velocities = (self.inertia * self.velocities
                           + cognitive_pull + social_pull)
        self.velocities = np.clip(self.velocities, -self.max_velocity, self.max_velocity)
        self.positions = np.clip(self.positions + self.velocities,
                                 self.bounds[:, 0], self.bounds[:, 1])
        values = self._evaluate(self.positions)
        improved = values < self.personal_best_values
        self.personal_best[improved] = self.positions[improved]
        self.personal_best_values[improved] = values[improved]
        best_idx = int(np.argmin(values))
        if values[best_idx] < self.global_best_value:
            self.global_best = self.positions[best_idx].copy()
            self.global_best_value = float(values[best_idx])
        self.history.append(self.global_best_value)
        return self.global_best_value

    def optimize(self, iterations=100):
        """Run ``iterations`` swarm updates. Returns (best_x, best_value)."""
        if not isinstance(iterations, int) or iterations <= 0:
            raise ValueError("iterations must be a positive integer")
        self.initialise()
        for _ in range(iterations):
            self.step()
        return self.global_best.copy(), self.global_best_value

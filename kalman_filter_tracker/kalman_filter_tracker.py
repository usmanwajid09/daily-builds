"""Constant-velocity Kalman filter tracker (1D/2D, or any dimension).

State per dimension is [position, velocity]; dimensions are independent
but updated jointly with numpy block matrices. Predict with a motion
model, then correct with a noisy position measurement.
"""
from __future__ import annotations
import numpy as np


class KalmanFilterTracker:
    def __init__(self, dim=1, dt=1.0, process_noise=0.01,
                 measurement_noise=1.0, initial_position=None,
                 initial_velocity=None):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer")
        if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a positive number")
        if not np.isscalar(process_noise) or not np.isfinite(process_noise) or process_noise < 0:
            raise ValueError("process_noise must be a number >= 0")
        if not np.isscalar(measurement_noise) or not np.isfinite(measurement_noise) or measurement_noise <= 0:
            raise ValueError("measurement_noise must be a positive number")
        self.dim, self.dt = dim, float(dt)
        pos = self._as_vector(initial_position, "initial_position")
        vel = self._as_vector(initial_velocity, "initial_velocity")
        # State layout: [positions..., velocities...]
        self.state = np.concatenate([pos, vel])
        self.covariance = np.eye(2 * dim) * 10.0
        f = np.eye(2 * dim)
        f[:dim, dim:] = np.eye(dim) * dt
        self._f = f
        # Discrete white-noise acceleration model, per dimension
        q_block = process_noise * np.array(
            [[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        q = np.zeros((2 * dim, 2 * dim))
        for d in range(dim):
            idx = [d, dim + d]
            q[np.ix_(idx, idx)] = q_block
        self._q = q
        h = np.zeros((dim, 2 * dim)); h[:, :dim] = np.eye(dim)
        self._h = h
        self._r = np.eye(dim) * float(measurement_noise)

    def _as_vector(self, value, name):
        if value is None:
            return np.zeros(self.dim)
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = np.full(self.dim, float(arr))
        if arr.shape != (self.dim,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be a finite scalar or length-{self.dim} sequence")
        return arr

    @property
    def position(self):
        return self.state[:self.dim].copy()

    @property
    def velocity(self):
        return self.state[self.dim:].copy()

    def predict(self):
        """Advance the state by dt; returns the predicted position."""
        self.state = self._f @ self.state
        self.covariance = self._f @ self.covariance @ self._f.T + self._q
        return self.position

    def update(self, measurement):
        """Correct the state with a position measurement; returns position."""
        z = self._as_vector(measurement, "measurement")
        innovation = z - self._h @ self.state
        s = self._h @ self.covariance @ self._h.T + self._r
        gain = self.covariance @ self._h.T @ np.linalg.inv(s)
        self.state = self.state + gain @ innovation
        self.covariance = (np.eye(2 * self.dim) - gain @ self._h) @ self.covariance
        return self.position

    def step(self, measurement):
        """One predict+update cycle; returns the filtered position."""
        self.predict()
        return self.update(measurement)

    def track(self, measurements):
        """Filter a sequence of measurements; returns (T, dim) positions."""
        arr = np.asarray(measurements, dtype=float)
        if arr.ndim == 1 and self.dim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[1] != self.dim or arr.shape[0] == 0:
            raise ValueError(f"measurements must have shape (T, {self.dim}) with T >= 1")
        if not np.all(np.isfinite(arr)):
            raise ValueError("measurements must be finite")
        return np.array([self.step(z) for z in arr])

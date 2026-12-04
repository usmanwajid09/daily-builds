"""Tests for differential_evolution."""

import numpy as np
import pytest

from differential_evolution.model import (
    ackley,
    differential_evolution,
    rastrigin,
    sphere,
)


def test_benchmarks_at_origin():
    assert sphere(np.zeros(5)) == pytest.approx(0.0)
    assert rastrigin(np.zeros(5)) == pytest.approx(0.0)
    assert ackley(np.zeros(5)) == pytest.approx(0.0)
    assert sphere(np.ones(3)) == pytest.approx(3.0)
    # rastrigin at (1, 0, ...) is strictly positive
    assert rastrigin(np.array([1.0, 0.0])) > 0
    with pytest.raises(ValueError):
        sphere(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        rastrigin(np.zeros(3).reshape(1, 3))


def test_de_minimises_sphere():
    res = differential_evolution(sphere, [(-5, 5)] * 3, pop_size=10,
                                 max_iter=100, seed=0)
    assert res["fun"] < 1e-6
    assert np.allclose(res["x"], 0.0, atol=1e-3)
    assert res["nfev"] > 0
    assert len(res["history"]) == res["niter"] + 1
    assert res["history"][-1] <= res["history"][0]  # never gets worse


def test_de_minimises_rastrigin():
    res = differential_evolution(rastrigin, [(-5.12, 5.12)] * 5,
                                 pop_size=15, max_iter=300, seed=0)
    assert res["fun"] < 1e-4
    assert np.allclose(res["x"], 0.0, atol=1e-2)


def test_de_minimises_ackley():
    res = differential_evolution(ackley, [(-5, 5)] * 2, pop_size=10,
                                 max_iter=150, seed=1)
    assert res["fun"] < 1e-4


def test_de_respects_bounds():
    def f(x):
        return float(np.sum((x - 100.0) ** 2))  # optimum far outside

    res = differential_evolution(f, [(-1, 1)] * 2, pop_size=10,
                                 max_iter=50, seed=0)
    assert np.all(res["x"] >= -1) and np.all(res["x"] <= 1)
    assert np.allclose(res["x"], 1.0, atol=1e-6)  # closest corner


def test_de_beats_random_search_on_rastrigin():
    rng = np.random.default_rng(0)
    res = differential_evolution(rastrigin, [(-5.12, 5.12)] * 3,
                                 pop_size=10, max_iter=100, seed=0)
    lo = np.full(3, -5.12)
    hi = np.full(3, 5.12)
    best_random = min(
        rastrigin(lo + rng.random(3) * (hi - lo))
        for _ in range(res["nfev"]))
    assert res["fun"] < best_random


def test_reproducible_with_seed():
    a = differential_evolution(sphere, [(-5, 5)] * 2, seed=42, max_iter=20)
    b = differential_evolution(sphere, [(-5, 5)] * 2, seed=42, max_iter=20)
    assert a["fun"] == b["fun"]
    assert np.allclose(a["x"], b["x"])
    c = differential_evolution(sphere, [(-5, 5)] * 2, seed=43, max_iter=20)
    assert c["fun"] != a["fun"] or not np.allclose(c["x"], a["x"])


def test_validation_errors():
    with pytest.raises(ValueError):
        differential_evolution(sphere, [])
    with pytest.raises(ValueError):
        differential_evolution(sphere, [(5, -5)])
    with pytest.raises(ValueError):
        differential_evolution(sphere, [(0, 1, 2)])
    with pytest.raises(ValueError):
        differential_evolution(sphere, [(-5, 5)], pop_size=4)
    with pytest.raises(ValueError):
        differential_evolution(sphere, [(-5, 5)], max_iter=0)
    with pytest.raises(ValueError):
        differential_evolution(sphere, [(-5, 5)], F=0.0)
    with pytest.raises(ValueError):
        differential_evolution(sphere, [(-5, 5)], F=2.5)
    with pytest.raises(ValueError):
        differential_evolution(sphere, [(-5, 5)], CR=1.5)
    with pytest.raises(ValueError):
        differential_evolution("not a function", [(-5, 5)])
    with pytest.raises(ValueError):
        differential_evolution(lambda x: np.nan, [(-5, 5)], max_iter=5)

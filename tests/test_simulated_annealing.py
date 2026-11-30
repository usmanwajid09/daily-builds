"""Tests for simulated_annealing."""

import numpy as np
import pytest

from simulated_annealing.model import rastrigin, simulated_annealing, sphere


def test_sphere_minimum_at_origin():
    assert sphere([0.0, 0.0, 0.0]) == pytest.approx(0.0)
    assert sphere([1.0, 2.0, 2.0]) == pytest.approx(9.0)
    assert sphere([3.0]) == pytest.approx(9.0)


def test_rastrigin_minimum_at_origin_and_positive_elsewhere():
    assert rastrigin([0.0, 0.0]) == pytest.approx(0.0)
    assert rastrigin([1.0, 0.0]) > 0
    assert rastrigin([0.5, -0.5]) > 0


def test_benchmarks_reject_bad_input():
    with pytest.raises(ValueError):
        sphere([])
    with pytest.raises(ValueError):
        sphere([[1.0, 2.0]])
    with pytest.raises(ValueError):
        rastrigin([])


def test_sa_minimises_sphere_close_to_zero():
    result = simulated_annealing(sphere, bounds=[(-5, 5)] * 3,
                                 iterations=10000, temp0=5.0,
                                 cooling_rate=0.9995, seed=0)
    assert result["fun"] < 0.01
    assert np.linalg.norm(result["x"]) < 0.1
    assert result["n_evaluations"] == 10001
    assert len(result["history"]) == 10000


def test_sa_history_never_increases():
    result = simulated_annealing(sphere, bounds=[(-5, 5)] * 2,
                                 iterations=1000, seed=2)
    assert np.all(np.diff(result["history"]) <= 0)


def test_sa_escapes_rastrigin_local_minimum():
    result = simulated_annealing(rastrigin, bounds=[(-5.12, 5.12)] * 2,
                                 iterations=20000, temp0=10.0,
                                 cooling_rate=0.9997, step_size=0.3, seed=1)
    assert result["fun"] < 0.5


def test_sa_reproducible_with_seed():
    kwargs = dict(bounds=[(-5, 5)] * 2, iterations=500, temp0=5.0, seed=7)
    a = simulated_annealing(sphere, **kwargs)
    b = simulated_annealing(sphere, **kwargs)
    assert a["fun"] == b["fun"]
    assert np.array_equal(a["x"], b["x"])


def test_sa_validation_errors():
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[(5, -5)])
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[])
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[(-5, 5)], iterations=0)
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[(-5, 5)], temp0=0)
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[(-5, 5)], cooling_rate=1.0)
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[(-5, 5)], min_temp=10.0, temp0=5.0)
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[(-5, 5)], x0=[99.0])
    with pytest.raises(ValueError):
        simulated_annealing(sphere, bounds=[(-5, 5)], x0=[1.0, 2.0])
    with pytest.raises(TypeError):
        simulated_annealing("not callable", bounds=[(-5, 5)])
    with pytest.raises(ValueError):
        simulated_annealing(lambda x: float("nan"), bounds=[(-5, 5)],
                            iterations=10, seed=0)


def test_sa_accepts_explicit_start_point():
    result = simulated_annealing(sphere, bounds=[(-5, 5)] * 2,
                                 iterations=500, x0=[0.0, 0.0], seed=3)
    assert result["fun"] == pytest.approx(0.0)

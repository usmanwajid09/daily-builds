"""Tests for bayesian_optimization."""

import numpy as np
import pytest

from bayesian_optimization.model import (
    BayesianOptimizer,
    GaussianProcess,
    expected_improvement,
    random_search,
    rbf_kernel,
)


def objective(x):
    return float(np.sin(3 * x) + 0.5 * np.cos(5 * x))


def test_rbf_kernel_shape_symmetry_and_diagonal():
    k = rbf_kernel([0.0, 1.0, 2.0], [0.0, 1.0])
    assert k.shape == (3, 2)
    assert np.allclose(k, rbf_kernel([0.0, 1.0], [0.0, 1.0, 2.0]).T)
    assert np.allclose(np.diag(rbf_kernel([0.0, 1.0], [0.0, 1.0])), 1.0)
    # Kernel decays with distance.
    assert rbf_kernel([0.0], [2.0])[0, 0] < rbf_kernel([0.0], [0.5])[0, 0]
    with pytest.raises(ValueError):
        rbf_kernel([0.0], [1.0], length_scale=0)
    with pytest.raises(ValueError):
        GaussianProcess(length_scale=-1)


def test_gp_interpolates_training_points():
    gp = GaussianProcess(length_scale=0.5, signal_variance=1.0)
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([1.0, -2.0, 0.5])
    gp.fit(x, y)
    mean, std = gp.predict(x)
    assert np.allclose(mean, y, atol=1e-4)
    assert np.all(std < 1e-2)  # near-zero uncertainty at observed points
    mean_new, std_new = gp.predict(np.array([0.5]))
    assert std_new[0] > 0.1  # real uncertainty between observations


def test_gp_predict_before_fit_and_bad_data_raise():
    gp = GaussianProcess()
    with pytest.raises(RuntimeError):
        gp.predict([0.5])
    with pytest.raises(ValueError):
        gp.fit([0.0, 1.0], [1.0])
    with pytest.raises(ValueError):
        gp.fit([], [])
    with pytest.raises(ValueError):
        gp.fit([0.0, np.nan], [1.0, 2.0])


def test_expected_improvement_prefers_uncertain_promising_points():
    gp = GaussianProcess(length_scale=0.5, signal_variance=1.0)
    gp.fit(np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.0, 0.0]))
    ei = expected_improvement(np.array([0.5, 1.0, 3.0]), gp, best_observed=0.0)
    assert ei.shape == (3,)
    assert np.all(ei >= 0)
    # At an observed point the improvement is ~0; elsewhere it is positive.
    assert ei[1] < 1e-6
    assert ei[0] > 0
    assert ei[2] > 0
    with pytest.raises(ValueError):
        expected_improvement(np.array([0.5]), gp, 0.0, xi=-1)


def test_optimizer_beats_random_search_on_multimodal_function():
    grid = np.linspace(0.0, 3.0, 10001)
    true_best = max(objective(x) for x in grid)
    bo = BayesianOptimizer(objective, 0.0, 3.0, length_scale=0.4,
                           signal_variance=1.0, xi=0.01, seed=0)
    best_x, best_y = bo.optimise(n_init=5, n_iterations=15)
    assert 0.0 <= best_x <= 3.0
    assert len(bo.x_observed) == 20
    assert true_best - best_y < 0.05
    rand_x, rand_y = random_search(objective, 0.0, 3.0, n_evaluations=20, seed=0)
    assert best_y >= rand_y  # BO is at least as good as random search here


def test_optimizer_validation():
    with pytest.raises(ValueError):
        BayesianOptimizer(objective, 3.0, 0.0)
    with pytest.raises(TypeError):
        BayesianOptimizer("not callable", 0.0, 1.0)
    bo = BayesianOptimizer(objective, 0.0, 3.0, seed=1)
    with pytest.raises(RuntimeError):
        bo.suggest()
    with pytest.raises(ValueError):
        bo.observe(5.0)
    with pytest.raises(ValueError):
        bo.optimise(n_init=0)
    with pytest.raises(ValueError):
        random_search(objective, 0.0, 1.0, n_evaluations=0)

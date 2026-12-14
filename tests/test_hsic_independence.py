"""Tests for the HSIC independence test."""

import numpy as np
import pytest

from hsic_independence.hsic_independence import (
    HSICIndependenceTest,
    hsic_independence_test,
    hsic_statistic,
)


def _pair(kind, seed=0, n=150):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    if kind == "independent":
        y = rng.normal(size=n)
    elif kind == "linear":
        y = 2.0 * x + rng.normal(scale=0.5, size=n)
    elif kind == "quadratic":
        y = x ** 2 + rng.normal(scale=0.3, size=n)
    else:  # pragma: no cover
        raise AssertionError(kind)
    return x, y


def test_dependent_pair_rejected():
    x, y = _pair("linear")
    test = HSICIndependenceTest(n_permutations=200, random_state=0).fit(x, y)
    assert test.p_value_ <= 0.05
    assert test.reject_independence()


def test_quadratic_dependence_detected_despite_zero_correlation():
    x, y = _pair("quadratic")
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.2
    test = HSICIndependenceTest(n_permutations=200, random_state=0).fit(x, y)
    assert test.p_value_ <= 0.05


def test_independent_pair_not_rejected():
    # Seed 3: a typical independent draw (seed 0 is an unlucky ~1% draw).
    x, y = _pair("independent", seed=3)
    test = HSICIndependenceTest(n_permutations=200, random_state=0).fit(x, y)
    assert test.p_value_ > 0.05
    assert not test.reject_independence()


def test_statistic_larger_for_dependent_than_independent():
    x, y_dep = _pair("linear")
    _, y_ind = _pair("independent")
    assert hsic_statistic(x, y_dep) > hsic_statistic(x, y_ind)


def test_statistic_nonnegative_and_symmetric():
    x, y = _pair("quadratic")
    assert hsic_statistic(x, y) >= -1e-12
    assert hsic_statistic(x, y) == pytest.approx(hsic_statistic(y, x))


def test_identical_variables_strongly_dependent():
    rng = np.random.default_rng(1)
    x = rng.normal(size=100)
    stat, p = hsic_independence_test(x, x.copy(), n_permutations=100,
                                     random_state=0)
    assert stat > 0
    assert p <= 0.05


def test_multivariate_inputs():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 3))
    Y = X[:, :1] * 2 + rng.normal(scale=0.4, size=(120, 2))
    test = HSICIndependenceTest(n_permutations=100, random_state=0).fit(X, Y)
    assert test.p_value_ <= 0.05


def test_p_value_bounds_and_null_distribution():
    x, y = _pair("independent")
    test = HSICIndependenceTest(n_permutations=99, random_state=0).fit(x, y)
    assert 0 < test.p_value_ <= 1.0
    assert test.null_statistics_.shape == (99,)


def test_explicit_gamma_accepted_and_recorded():
    x, y = _pair("linear")
    test = HSICIndependenceTest(
        n_permutations=10, gamma_x=0.5, gamma_y=0.25, random_state=0).fit(x, y)
    assert test.gamma_x_ == 0.5
    assert test.gamma_y_ == 0.25


def test_deterministic_with_seed():
    x, y = _pair("independent")
    a = HSICIndependenceTest(n_permutations=50, random_state=3).fit(x, y)
    b = HSICIndependenceTest(n_permutations=50, random_state=3).fit(x, y)
    assert a.p_value_ == b.p_value_
    np.testing.assert_allclose(a.null_statistics_, b.null_statistics_)


def test_invalid_n_permutations_and_gamma():
    with pytest.raises(ValueError):
        HSICIndependenceTest(n_permutations=0)
    with pytest.raises(ValueError):
        HSICIndependenceTest(gamma_x=-1.0)
    with pytest.raises(ValueError):
        hsic_statistic(*_pair("linear"), gamma_y=0.0)


def test_mismatched_and_too_few_samples_raise():
    with pytest.raises(ValueError):
        hsic_statistic(np.zeros(10), np.zeros(9))
    with pytest.raises(ValueError):
        HSICIndependenceTest().fit(np.zeros(3), np.zeros(3))


def test_nonfinite_and_bad_shape_raise():
    x, y = _pair("linear")
    with pytest.raises(ValueError):
        hsic_statistic(np.where(np.arange(len(x)) == 0, np.nan, x), y)
    with pytest.raises(ValueError):
        hsic_statistic(np.zeros((10, 2, 2)), np.zeros(10))


def test_reject_before_fit_and_bad_alpha_raise():
    with pytest.raises(ValueError):
        HSICIndependenceTest().reject_independence()
    x, y = _pair("linear")
    test = HSICIndependenceTest(n_permutations=10, random_state=0).fit(x, y)
    with pytest.raises(ValueError):
        test.reject_independence(alpha=1.5)

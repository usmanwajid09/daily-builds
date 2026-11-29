import numpy as np
import pytest

from bayesian_linear_regression.model import BayesianLinearRegression


def _data(seed=42, n=100, noise=0.5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=(n, 1))
    y = 3.0 * x[:, 0] - 2.0 + rng.normal(0, noise, size=n)
    return x, y


def test_recovers_true_weights():
    x, y = _data()
    m = BayesianLinearRegression(alpha=1.0, beta=4.0).fit(x, y)
    assert abs(m.coef_[0] - 3.0) < 0.2
    assert abs(m.intercept_ + 2.0) < 0.2


def test_high_r2():
    x, y = _data()
    m = BayesianLinearRegression(alpha=1.0, beta=4.0).fit(x, y)
    assert m.score(x, y) > 0.95


def test_predictive_std_positive_and_grows_far_away():
    x, y = _data()
    m = BayesianLinearRegression(alpha=1.0, beta=4.0).fit(x, y)
    _, std_near = m.predict(np.array([[0.0]]), return_std=True)
    _, std_far = m.predict(np.array([[10.0]]), return_std=True)
    assert std_near[0] > 0
    assert std_far[0] > std_near[0]


def test_predictive_std_matches_noise_level():
    # With beta = 1/noise^2 the mean predictive std should be ~ noise.
    x, y = _data(noise=0.5)
    m = BayesianLinearRegression(alpha=1.0, beta=4.0).fit(x, y)
    _, std = m.predict(x, return_std=True)
    assert 0.4 < float(np.mean(std)) < 0.7


def test_interval_coverage_reasonable():
    x, y = _data(n=400)
    m = BayesianLinearRegression(alpha=1.0, beta=4.0).fit(x, y)
    mean, std = m.predict(x, return_std=True)
    coverage = float(np.mean(np.abs(y - mean) <= 1.96 * std))
    assert coverage > 0.85


def test_posterior_cov_symmetric_psd():
    x, y = _data()
    m = BayesianLinearRegression(alpha=1.0, beta=4.0).fit(x, y)
    cov = m.posterior_cov_
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_log_marginal_likelihood_finite():
    x, y = _data()
    m = BayesianLinearRegression(alpha=1.0, beta=4.0).fit(x, y)
    assert np.isfinite(m.log_marginal_likelihood_)


def test_stronger_prior_shrinks_weights():
    x, y = _data()
    m_weak = BayesianLinearRegression(alpha=0.01, beta=4.0).fit(x, y)
    m_strong = BayesianLinearRegression(alpha=1000.0, beta=4.0).fit(x, y)
    assert np.linalg.norm(m_strong.coef_) < np.linalg.norm(m_weak.coef_)


def test_invalid_alpha_beta():
    with pytest.raises(ValueError):
        BayesianLinearRegression(alpha=0)
    with pytest.raises(ValueError):
        BayesianLinearRegression(beta=-1.0)


def test_predict_before_fit_raises():
    with pytest.raises(ValueError, match="not fitted"):
        BayesianLinearRegression().predict(np.array([[1.0]]))


def test_length_mismatch_raises():
    x, y = _data()
    with pytest.raises(ValueError, match="inconsistent lengths"):
        BayesianLinearRegression().fit(x, y[:-1])


def test_wrong_feature_count_raises():
    x, y = _data()
    m = BayesianLinearRegression().fit(x, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.zeros((5, 3)))


def test_no_intercept_mode():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 2, size=(50, 1))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.1, size=50)
    m = BayesianLinearRegression(alpha=1.0, beta=100.0,
                                 fit_intercept=False).fit(x, y)
    assert m.intercept_ == 0.0
    assert abs(m.coef_[0] - 2.0) < 0.2


def test_score_zero_variance_y_raises():
    x = np.random.default_rng(0).normal(0, 1, size=(10, 1))
    m = BayesianLinearRegression().fit(x, np.ones(10))
    with pytest.raises(ValueError, match="zero variance"):
        m.score(x, np.ones(10))

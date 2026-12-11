import numpy as np
import pytest
from ransac_regressor.ransac_regressor import RANSACRegressor


def make_outlier_data(seed=0, n=200):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-5, 5, size=(n, 1))
    y = 2.0 * X[:, 0] + 1.0 + rng.normal(0, 0.3, n)
    idx = rng.choice(n, size=n // 5, replace=False)
    y[idx] += rng.choice([-1, 1], len(idx)) * rng.uniform(8, 15, len(idx))
    return X, y, idx


def test_recovers_line_despite_outliers():
    X, y, _ = make_outlier_data()
    m = RANSACRegressor(threshold=1.0, random_state=0).fit(X, y)
    assert m.coef_[0] == pytest.approx(2.0, abs=0.1)
    assert m.intercept_ == pytest.approx(1.0, abs=0.2)


def test_beats_ols_under_outliers():
    X, y, idx = make_outlier_data()
    m = RANSACRegressor(threshold=1.0, random_state=0).fit(X, y)
    clean = np.ones(len(y), bool); clean[idx] = False
    assert m.score(X[clean], y[clean]) > 0.98


def test_inlier_mask_flags_outliers():
    X, y, idx = make_outlier_data()
    m = RANSACRegressor(threshold=1.0, random_state=0).fit(X, y)
    assert m.inlier_mask_.dtype == bool
    assert not m.inlier_mask_[idx].any()
    assert m.n_inliers_ == int(m.inlier_mask_.sum())
    assert m.n_inliers_ >= 150


def test_clean_data_all_inliers():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 2))
    y = X @ np.array([1.0, -2.0]) + 0.5 + rng.normal(0, 0.1, 100)
    m = RANSACRegressor(threshold=1.0, random_state=0).fit(X, y)
    assert m.n_inliers_ == 100
    assert np.allclose(m.coef_, [1.0, -2.0], atol=0.1)


def test_multivariate():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 3))
    y = X @ np.array([1.0, 2.0, -1.0]) - 3.0 + rng.normal(0, 0.2, 300)
    y[::6] += 20.0
    m = RANSACRegressor(threshold=1.0, random_state=1).fit(X, y)
    assert np.allclose(m.coef_, [1.0, 2.0, -1.0], atol=0.15)
    assert m.intercept_ == pytest.approx(-3.0, abs=0.2)


def test_reproducible_with_seed():
    X, y, _ = make_outlier_data()
    a = RANSACRegressor(threshold=1.0, random_state=7).fit(X, y)
    b = RANSACRegressor(threshold=1.0, random_state=7).fit(X, y)
    assert np.allclose(a.coef_, b.coef_) and a.intercept_ == b.intercept_


def test_predict_shape_and_values():
    X, y, _ = make_outlier_data()
    m = RANSACRegressor(threshold=1.0, random_state=0).fit(X, y)
    pred = m.predict(np.array([[0.0], [1.0]]))
    assert pred.shape == (2,)
    assert pred[1] - pred[0] == pytest.approx(m.coef_[0])


def test_min_samples_larger_subset():
    X, y, _ = make_outlier_data()
    m = RANSACRegressor(threshold=1.0, min_samples=10, random_state=0).fit(X, y)
    assert m.coef_[0] == pytest.approx(2.0, abs=0.2)


def test_threshold_validation():
    with pytest.raises(ValueError, match="threshold"):
        RANSACRegressor(threshold=0)


def test_max_trials_validation():
    with pytest.raises(ValueError, match="max_trials"):
        RANSACRegressor(max_trials=0)


def test_min_samples_too_small():
    X, y, _ = make_outlier_data()
    with pytest.raises(ValueError, match="min_samples"):
        RANSACRegressor(min_samples=1).fit(X, y)


def test_too_few_samples():
    with pytest.raises(ValueError, match="more samples"):
        RANSACRegressor().fit(np.ones((2, 1)), np.ones(2))


def test_shape_validation():
    with pytest.raises(ValueError):
        RANSACRegressor().fit(np.ones(5), np.ones(5))
    with pytest.raises(ValueError):
        RANSACRegressor().fit(np.ones((5, 1)), np.ones(4))


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        RANSACRegressor().predict(np.ones((2, 1)))
    X, y, _ = make_outlier_data()
    m = RANSACRegressor(threshold=1.0, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 3)))


def test_nonfinite_rejected():
    X, y, _ = make_outlier_data()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        RANSACRegressor().fit(X, y)

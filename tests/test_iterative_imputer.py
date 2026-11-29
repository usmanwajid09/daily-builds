import numpy as np
import pytest

from iterative_imputer.model import IterativeImputer


def _data(seed=42, n=300):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, size=n)
    x2 = 0.8 * x1 + rng.normal(0, 0.6, size=n)
    x3 = x1 + x2 + rng.normal(0, 0.5, size=n)
    return np.column_stack([x1, x2, x3])


def _masked(seed=7, frac=0.2):
    rng = np.random.default_rng(seed)
    X = _data()
    mask = rng.random(X.shape) < frac
    Xm = X.copy()
    Xm[mask] = np.nan
    return X, Xm, mask


def _mean_rmse(X, Xm, mask):
    means = np.nanmean(Xm, axis=0)
    X_mean = Xm.copy()
    for j in range(X.shape[1]):
        X_mean[mask[:, j], j] = means[j]
    return float(np.sqrt(np.mean((X_mean[mask] - X[mask]) ** 2)))


def test_no_nans_after_fit_transform():
    _, Xm, _ = _masked()
    out = IterativeImputer().fit_transform(Xm)
    assert not np.isnan(out).any()
    assert out.shape == Xm.shape


def test_beats_mean_imputation():
    X, Xm, mask = _masked()
    out = IterativeImputer(max_iter=10).fit_transform(Xm)
    rmse = float(np.sqrt(np.mean((out[mask] - X[mask]) ** 2)))
    assert rmse < _mean_rmse(X, Xm, mask)


def test_observed_values_unchanged():
    _, Xm, mask = _masked()
    out = IterativeImputer().fit_transform(Xm)
    assert np.allclose(out[~mask], Xm[~mask])


def test_transform_new_data():
    X, Xm, _ = _masked()
    imp = IterativeImputer(max_iter=10).fit(Xm)
    X_new = _data(seed=99)[:50].copy()
    rng = np.random.default_rng(5)
    new_mask = rng.random(X_new.shape) < 0.2
    X_new[new_mask] = np.nan
    out = imp.transform(X_new)
    assert not np.isnan(out).any()
    assert np.allclose(out[~new_mask], X_new[~new_mask])


def test_missing_columns_recorded():
    _, Xm, _ = _masked()
    imp = IterativeImputer().fit(Xm)
    assert imp.missing_columns_.tolist() == [0, 1, 2]
    assert imp.n_features_in_ == 3


def test_all_missing_column_raises():
    X = _data()
    X[:, 1] = np.nan
    with pytest.raises(ValueError, match="entirely missing"):
        IterativeImputer().fit(X)


def test_infinite_values_raise():
    _, Xm, _ = _masked()
    Xm[0, 0] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        IterativeImputer().fit(Xm)


def test_no_missing_returns_unchanged_copy():
    X = _data()
    out = IterativeImputer().fit_transform(X)
    assert np.allclose(out, X)
    assert out is not X


def test_invalid_hyperparameters():
    with pytest.raises(ValueError):
        IterativeImputer(max_iter=0)
    with pytest.raises(ValueError):
        IterativeImputer(tol=0)
    with pytest.raises(ValueError):
        IterativeImputer(alpha=-1)


def test_transform_before_fit_raises():
    _, Xm, _ = _masked()
    with pytest.raises(ValueError, match="not fitted"):
        IterativeImputer().transform(Xm)


def test_wrong_feature_count_raises():
    _, Xm, _ = _masked()
    imp = IterativeImputer().fit(Xm)
    with pytest.raises(ValueError, match="features"):
        imp.transform(np.zeros((5, 2)))


def test_1d_input_raises():
    with pytest.raises(ValueError, match="2-dimensional"):
        IterativeImputer().fit(np.array([1.0, np.nan, 3.0]))


def test_fit_transform_matches_fit_then_transform():
    _, Xm, _ = _masked()
    a = IterativeImputer(max_iter=10).fit_transform(Xm)
    imp = IterativeImputer(max_iter=10).fit(Xm)
    b = imp.transform(Xm)
    assert np.allclose(a, b)


def test_converges_within_max_iter_on_easy_data():
    # Perfectly linear data: one round should nearly solve it.
    rng = np.random.default_rng(0)
    x1 = rng.normal(0, 1, size=100)
    X = np.column_stack([x1, 2 * x1])
    Xm = X.copy()
    Xm[::5, 1] = np.nan
    imp = IterativeImputer(max_iter=10, tol=1e-3).fit(Xm)
    out = imp.transform(Xm)
    rmse = float(np.sqrt(np.mean((out[np.isnan(Xm)] - X[np.isnan(Xm)]) ** 2)))
    assert rmse < 0.05

"""Tests for ftrl_optimizer."""
import numpy as np
import pytest

from ftrl_optimizer.ftrl_optimizer import FTRLLogisticRegression


def make_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 6))
    logits = 2 * X[:, 0] - X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    return X, y


def test_learns_signal():
    X, y = make_data()
    model = FTRLLogisticRegression(alpha=0.5).fit(X, y, epochs=5)
    assert model.score(X, y) > 0.8
    assert model.coef_[0] > 0 and model.coef_[1] < 0


def test_l1_induces_sparsity():
    X, y = make_data()
    sparse = FTRLLogisticRegression(alpha=0.5, l1=10.0).fit(X, y, epochs=1)
    dense = FTRLLogisticRegression(alpha=0.5, l1=0.0).fit(X, y, epochs=1)
    assert sparse.sparsity() > dense.sparsity()
    assert sparse.sparsity() >= 1 / 3  # noise features pruned
    assert sparse.coef_[0] != 0 and sparse.coef_[1] != 0  # signal kept


def test_predict_proba_range():
    X, y = make_data()
    model = FTRLLogisticRegression().fit(X, y, epochs=2)
    p = model.predict_proba(X)
    assert p.shape == (len(X),)
    assert np.all((p > 0) & (p < 1))


def test_online_partial_fit_matches_epochs_count():
    X, y = make_data(200)
    model = FTRLLogisticRegression()
    for i in range(len(X)):
        model.partial_fit(X[i], y[i])
    assert model.n_updates_ == 200
    assert model.score(X, y) > 0.7


def test_single_sample_predict():
    X, y = make_data()
    model = FTRLLogisticRegression().fit(X, y, epochs=2)
    assert model.predict_proba(X[0]).shape == (1,)


def test_more_training_improves_log_loss():
    X, y = make_data()
    def log_loss(model):
        p = np.clip(model.predict_proba(X), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    early = FTRLLogisticRegression(alpha=0.5).fit(X, y, epochs=1)
    late = FTRLLogisticRegression(alpha=0.5).fit(X, y, epochs=10)
    assert log_loss(late) < log_loss(early)


def test_invalid_params():
    for kwargs in [
    {"alpha": 0}, {"alpha": -0.1}, {"beta": -1}, {"l1": -0.5}, {"l2": -1},
]:
        with pytest.raises(ValueError):
            FTRLLogisticRegression(**kwargs)


def test_bad_labels_rejected():
    X, y = make_data(50)
    y = y.copy(); y[0] = 2
    with pytest.raises(ValueError, match="0 or 1"):
        FTRLLogisticRegression().partial_fit(X, y)


def test_length_mismatch():
    X, y = make_data(50)
    with pytest.raises(ValueError, match="inconsistent lengths"):
        FTRLLogisticRegression().partial_fit(X, y[:-1])


def test_feature_mismatch_after_init():
    X, y = make_data(50)
    model = FTRLLogisticRegression().partial_fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.partial_fit(np.zeros((5, 3)), np.zeros(5, dtype=int))
    with pytest.raises(ValueError, match="features"):
        model.predict_proba(np.zeros((5, 3)))


def test_predict_before_fit():
    with pytest.raises(ValueError, match="not seen any data"):
        FTRLLogisticRegression().predict_proba(np.zeros((2, 3)))


def test_coef_before_fit():
    with pytest.raises(ValueError, match="not seen any data"):
        _ = FTRLLogisticRegression().coef_


def test_non_finite_rejected():
    X, y = make_data(50)
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        FTRLLogisticRegression().partial_fit(X, y)


def test_bad_epochs():
    X, y = make_data(50)
    with pytest.raises(ValueError, match="epochs"):
        FTRLLogisticRegression().fit(X, y, epochs=0)

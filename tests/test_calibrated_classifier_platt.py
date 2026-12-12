import numpy as np
import pytest
from calibrated_classifier_platt.calibrated_classifier_platt import (
    CalibratedClassifierPlatt, brier_score, log_loss)


def make_data(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.where(y[:, None] == 1, 1.0, -1.0) + rng.normal(0, 1.3, (n, 3))
    return X, y


def test_accuracy():
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X[:1200], y[:1200])
    assert m.score(X[1200:], y[1200:]) > 0.85


def test_calibration_improves_brier_and_logloss():
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X[:1200], y[:1200])
    r = m.calibration_report(X[1200:], y[1200:])
    assert r["brier_after"] < r["brier_before"]
    assert r["logloss_after"] < r["logloss_before"]


def test_platt_slope_positive():
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X, y)
    assert m.platt_a_ > 0


def test_proba_rows_sum_to_one():
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X, y)
    for proba in (m.predict_proba(X[:20]),
                  m.predict_proba_uncalibrated(X[:20])):
        assert proba.shape == (20, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert np.all((proba > 0) & (proba < 1))


def test_proba_monotonic_in_margin():
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X, y)
    order = np.argsort(m.decision_function(X[:200]))
    p1 = m.predict_proba(X[:200])[order, 1]
    assert np.all(np.diff(p1) >= -1e-12)


def test_predict_matches_proba_argmax():
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X, y)
    assert np.array_equal(
        m.predict(X), m.classes_[np.argmax(m.predict_proba(X), axis=1)])


def test_split_sizes():
    X, y = make_data(n=1000)
    m = CalibratedClassifierPlatt(calib_fraction=0.25).fit(X, y)
    assert m.n_train_ + m.n_calib_ == 1000
    assert abs(m.n_calib_ - 250) <= 2


def test_brier_and_logloss_known_values():
    y = np.array([0, 1, 1, 0])
    perfect = np.array([0.0, 1.0, 1.0, 0.0])
    assert brier_score(y, perfect) == 0.0
    assert log_loss(y, perfect) < 1e-12
    assert brier_score(y, np.full(4, 0.5)) == pytest.approx(0.25)
    assert log_loss(y, np.full(4, 0.5)) == pytest.approx(np.log(2))


def test_metric_validation():
    with pytest.raises(ValueError):
        brier_score(np.array([0, 2]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        log_loss(np.array([0, 1]), np.array([0.5, 1.5]))
    with pytest.raises(ValueError):
        brier_score(np.array([0, 1]), np.array([0.5]))


def test_string_labels():
    X, y = make_data()
    labels = np.where(y == 1, "spam", "ham")
    m = CalibratedClassifierPlatt().fit(X[:1200], labels[:1200])
    assert set(m.predict(X[:10])) <= {"spam", "ham"}
    assert m.score(X[1200:], labels[1200:]) > 0.85


def test_report_keys_and_unseen_label():
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X, y)
    r = m.calibration_report(X[:100], y[:100])
    assert set(r) == {"brier_before", "brier_after", "logloss_before",
                      "logloss_after", "accuracy"}
    with pytest.raises(ValueError, match="not seen"):
        m.calibration_report(X[:5], np.array([0, 1, 2, 0, 1]))


def test_invalid_params():
    for kwargs in ({"calib_fraction": 0}, {"calib_fraction": 1},
                   {"alpha": -1}, {"eta": 0}, {"n_iter": 0}):
        with pytest.raises(ValueError):
            CalibratedClassifierPlatt(**kwargs)


def test_requires_exactly_two_classes():
    X, y = make_data()
    with pytest.raises(ValueError, match="two classes"):
        CalibratedClassifierPlatt().fit(X[:99], np.zeros(99, int))
    y3 = y.copy(); y3[:50] = 2
    with pytest.raises(ValueError, match="two classes"):
        CalibratedClassifierPlatt().fit(X, y3)


def test_too_few_samples_and_shape_validation():
    with pytest.raises(ValueError, match="at least 10"):
        CalibratedClassifierPlatt().fit(
            np.ones((6, 2)), np.array([0, 1, 0, 1, 0, 1]))
    X, y = make_data()
    with pytest.raises(ValueError):
        CalibratedClassifierPlatt().fit(X, y[:-1])
    with pytest.raises(ValueError, match="finite"):
        CalibratedClassifierPlatt().fit(
            np.full((20, 2), np.nan), np.array([0, 1] * 10))


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        CalibratedClassifierPlatt().predict(np.ones((2, 3)))
    X, y = make_data()
    m = CalibratedClassifierPlatt().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 5)))

import numpy as np
import pytest
from platt_scaling.platt import (PlattScaler, brier_score,
                                 expected_calibration_error, log_loss)


def make_data(seed=0, n=2000, scale=3.0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(scale=1.5, size=n)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    return scale * logits, y


def test_recovers_inverse_scale():
    scores, y = make_data()
    s = PlattScaler().fit(scores, y)
    assert s.coef_ == pytest.approx(1.0 / 3.0, abs=0.08)
    assert s.intercept_ == pytest.approx(0.0, abs=0.15)


def test_calibration_improves_brier_and_ece():
    scores, y = make_data()
    raw = 1.0 / (1.0 + np.exp(-scores))
    cal = PlattScaler().fit(scores, y).transform(scores)
    assert brier_score(y, cal) < brier_score(y, raw)
    assert expected_calibration_error(y, cal) < expected_calibration_error(y, raw)


def test_transform_in_unit_interval_and_monotone():
    scores, y = make_data()
    s = PlattScaler().fit(scores, y)
    grid = np.linspace(-10, 10, 50)
    p = s.transform(grid)
    assert np.all((p > 0) & (p < 1))
    assert np.all(np.diff(p) > 0)


def test_predict_proba_rows_sum_to_one():
    scores, y = make_data()
    proba = PlattScaler().fit(scores, y).predict_proba(scores[:20])
    assert proba.shape == (20, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_threshold():
    scores, y = make_data()
    s = PlattScaler().fit(scores, y)
    assert set(np.unique(s.predict(scores))) <= {0, 1}
    assert np.all(s.predict(scores, threshold=0.0) == 1)
    with pytest.raises(ValueError):
        s.predict(scores, threshold=1.5)


def test_separable_scores_stay_finite():
    scores = np.array([-5.0, -4.0, -3.0, 3.0, 4.0, 5.0])
    y = np.array([0, 0, 0, 1, 1, 1])
    s = PlattScaler().fit(scores, y)
    assert np.isfinite(s.coef_) and s.coef_ > 0
    assert np.all((s.transform(scores) > 0) & (s.transform(scores) < 1))


def test_negative_correlation_gives_negative_slope():
    scores, y = make_data()
    s = PlattScaler().fit(-scores, y)
    assert s.coef_ < 0


def test_metrics_dict():
    scores, y = make_data()
    m = PlattScaler().fit(scores, y).metrics(scores, y)
    assert set(m) == {"brier", "log_loss", "ece"}
    assert all(np.isfinite(v) and v >= 0 for v in m.values())


def test_brier_and_log_loss_known_values():
    y = np.array([0, 1])
    p = np.array([0.0, 1.0])
    assert brier_score(y, p) == pytest.approx(0.0)
    assert log_loss(y, p) == pytest.approx(0.0, abs=1e-12)
    assert brier_score(y, np.array([0.5, 0.5])) == pytest.approx(0.25)
    assert log_loss(y, np.array([0.5, 0.5])) == pytest.approx(np.log(2))


def test_ece_perfect_and_bad():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert expected_calibration_error(y, np.full(4, 0.9)) > 0.3


def test_rejects_non_binary_y():
    with pytest.raises(ValueError, match="binary"):
        PlattScaler().fit(np.array([0.0, 1.0]), np.array([0, 2]))


def test_rejects_single_class():
    with pytest.raises(ValueError, match="both classes"):
        PlattScaler().fit(np.array([0.0, 1.0]), np.array([1, 1]))


def test_rejects_bad_scores():
    with pytest.raises(ValueError):
        PlattScaler().fit(np.ones((3, 2)), np.array([0, 1, 0]))
    with pytest.raises(ValueError):
        PlattScaler().fit(np.array([0.0, np.inf]), np.array([0, 1]))


def test_transform_before_fit():
    with pytest.raises(ValueError, match="not fitted"):
        PlattScaler().transform(np.array([0.0]))


def test_metric_validation():
    with pytest.raises(ValueError):
        brier_score(np.array([0, 1]), np.array([0.5, 1.5]))
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([0, 1]), np.array([0.5, 0.5]), n_bins=0)
    with pytest.raises(ValueError):
        log_loss(np.array([0, 1]), np.array([0.5, 0.5]), eps=0.0)


def test_bad_hyperparams():
    with pytest.raises(ValueError):
        PlattScaler(regularization=-1.0)
    with pytest.raises(ValueError):
        PlattScaler(max_iter=0)

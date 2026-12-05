"""Tests for holt_winters."""
import numpy as np
import pytest

from holt_winters.model import HoltWinters


def make_series(seed=42, n=60):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (50 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12)
            + rng.normal(0, 1.5, size=n))


def test_forecast_length_and_shape():
    y = make_series()
    m = HoltWinters(seasonal_periods=12).fit(y)
    fc = m.forecast(12)
    assert fc.shape == (12,)
    assert np.all(np.isfinite(fc))


def test_forecast_follows_trend_and_season():
    y = make_series()
    m = HoltWinters(seasonal_periods=12).fit(y)
    fc = m.forecast(24)
    # Trend is +0.5/period, so the second season should sit ~6 above the first.
    assert np.mean(fc[12:]) > np.mean(fc[:12]) + 3.0
    # Seasonality: first 6 months of the cycle peak above the last 6.
    assert np.max(fc[:6]) > np.min(fc[:6]) + 5.0


def test_held_out_mae_small():
    y = make_series()
    m = HoltWinters(seasonal_periods=12).fit(y[:48])
    fc = m.forecast(12)
    mae = float(np.mean(np.abs(fc - y[48:])))
    assert mae < 4.0


def test_intervals_widen_with_horizon():
    y = make_series()
    m = HoltWinters(seasonal_periods=12).fit(y)
    lo, pt, hi = m.forecast_interval(12)
    widths = hi - lo
    assert np.all(np.diff(widths) > 0)
    assert np.all(lo <= pt) and np.all(pt <= hi)


def test_intervals_cover_most_held_out():
    y = make_series()
    m = HoltWinters(seasonal_periods=12).fit(y[:48])
    lo, _, hi = m.forecast_interval(12)
    covered = np.sum((y[48:] >= lo) & (y[48:] <= hi))
    assert covered >= 9


def test_explicit_params_used():
    y = make_series()
    m = HoltWinters(seasonal_periods=12, alpha=0.5, beta=0.2,
                    gamma=0.4).fit(y)
    assert (m.alpha_, m.beta_, m.gamma_) == (0.5, 0.2, 0.4)
    assert m.forecast(3).shape == (3,)


def test_trend_none_forecasts_flat_level():
    rng = np.random.default_rng(0)
    t = np.arange(48)
    y = 20 + 5 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 0.5, size=48)
    m = HoltWinters(seasonal_periods=12, trend="none").fit(y)
    assert m.trend_ == 0.0
    fc = m.forecast(12)
    assert abs(fc.mean() - 20) < 2.0


def test_too_short_series_rejected():
    with pytest.raises(ValueError):
        HoltWinters(seasonal_periods=12).fit(np.zeros(20))


def test_invalid_params():
    with pytest.raises(ValueError):
        HoltWinters(seasonal_periods=1)
    with pytest.raises(ValueError):
        HoltWinters(alpha=0.0)
    with pytest.raises(ValueError):
        HoltWinters(alpha=1.5)
    with pytest.raises(ValueError):
        HoltWinters(trend="multiplicative")


def test_invalid_y():
    with pytest.raises(ValueError):
        HoltWinters().fit(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        HoltWinters().fit(np.array([1.0, np.nan, 2.0] * 10))


def test_forecast_before_fit_raises():
    with pytest.raises(ValueError):
        HoltWinters().forecast(3)
    with pytest.raises(ValueError):
        HoltWinters().forecast(0)


def test_grid_search_beats_bad_params():
    y = make_series()
    good = HoltWinters(seasonal_periods=12).fit(y)
    bad = HoltWinters(seasonal_periods=12, alpha=0.9, beta=0.9,
                      gamma=0.9).fit(y)
    assert good.sse_ <= bad.sse_

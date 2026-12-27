import numpy as np
import pytest
from kalman_filter_tracker.kalman_filter_tracker import KalmanFilterTracker


def test_predict_moves_by_velocity():
    kf = KalmanFilterTracker(dim=1, dt=2.0, initial_position=10, initial_velocity=3)
    assert kf.predict()[0] == pytest.approx(16.0)

def test_update_pulls_toward_measurement():
    kf = KalmanFilterTracker(dim=1, initial_position=0)
    pos = kf.update(10.0)[0]
    assert 0 < pos < 10

def test_step_returns_position():
    kf = KalmanFilterTracker(dim=1)
    assert kf.step(1.0).shape == (1,)

def test_track_shape_1d():
    kf = KalmanFilterTracker(dim=1)
    out = kf.track([0.0, 1.0, 2.0, 3.0])
    assert out.shape == (4, 1)

def test_track_shape_2d():
    kf = KalmanFilterTracker(dim=2)
    out = kf.track([[0, 0], [1, 2], [2, 4]])
    assert out.shape == (3, 2)

def test_filtered_beats_raw_rmse():
    rng = np.random.default_rng(42)
    truth = 1.5 * np.arange(50)
    measurements = truth + rng.normal(0, 2.0, 50)
    kf = KalmanFilterTracker(dim=1, process_noise=0.01, measurement_noise=4.0,
                             initial_position=measurements[0])
    filtered = kf.track(measurements).ravel()
    raw = np.sqrt(np.mean((measurements - truth) ** 2))
    filt = np.sqrt(np.mean((filtered - truth) ** 2))
    assert filt < raw

def test_velocity_estimate_converges():
    kf = KalmanFilterTracker(dim=1, measurement_noise=0.01)
    kf.track(2.0 * np.arange(30))
    assert kf.velocity[0] == pytest.approx(2.0, abs=0.2)

def test_noiseless_tracking():
    kf = KalmanFilterTracker(dim=1, measurement_noise=1e-6,
                             initial_position=0, initial_velocity=1)
    out = kf.track(np.arange(1, 11, dtype=float)).ravel()
    assert out[-1] == pytest.approx(10.0, abs=0.1)

def test_covariance_stays_symmetric_positive_diag():
    kf = KalmanFilterTracker(dim=2)
    kf.track([[0, 0], [1, 1], [2, 2]])
    assert np.allclose(kf.covariance, kf.covariance.T, atol=1e-8)
    assert np.all(np.diag(kf.covariance) > 0)

def test_2d_velocity():
    kf = KalmanFilterTracker(dim=2, initial_position=[0, 0], initial_velocity=[1, -2])
    assert np.allclose(kf.predict(), [1, -2])

def test_invalid_params():
    for kwargs in [dict(dim=0), dict(dt=0), dict(dt=-1),
                   dict(process_noise=-1), dict(measurement_noise=0)]:
        with pytest.raises(ValueError):
            KalmanFilterTracker(**kwargs)

def test_invalid_measurement():
    kf = KalmanFilterTracker(dim=2)
    with pytest.raises(ValueError):
        kf.update([1.0])
    with pytest.raises(ValueError):
        kf.track([[0, 0], [np.nan, 1]])
    with pytest.raises(ValueError):
        kf.track([])

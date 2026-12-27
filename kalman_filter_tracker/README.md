# kalman_filter_tracker

Constant-velocity Kalman filter tracker (1D/2D or any dimension, numpy).
State per dimension is [position, velocity]; predict with the motion model,
correct with noisy position measurements.

## Run
```
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m kalman_filter_tracker.demo
~/workspace/db-venv/bin/python -m pytest tests/test_kalman_filter_tracker.py -q
```

## API
- `KalmanFilterTracker(dim=1, dt=1.0, process_noise=0.01, measurement_noise=1.0, initial_position=None, initial_velocity=None)`
- `predict()` / `update(measurement)` / `step(measurement)` -> position array
- `track(measurements)` -> `(T, dim)` filtered positions
- `.position`, `.velocity`, `.state`, `.covariance`

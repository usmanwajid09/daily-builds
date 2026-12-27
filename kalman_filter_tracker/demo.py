import numpy as np
try:
    from .kalman_filter_tracker import KalmanFilterTracker
except ImportError:
    from kalman_filter_tracker import KalmanFilterTracker

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    steps, velocity = 50, 1.5
    truth = velocity * np.arange(steps)
    measurements = truth + rng.normal(0, 2.0, steps)
    tracker = KalmanFilterTracker(dim=1, dt=1.0, process_noise=0.01,
                                  measurement_noise=4.0, initial_position=measurements[0])
    filtered = tracker.track(measurements).ravel()
    raw_rmse = float(np.sqrt(np.mean((measurements - truth) ** 2)))
    filtered_rmse = float(np.sqrt(np.mean((filtered - truth) ** 2)))
    print(f"tracking constant velocity {velocity}/step over {steps} steps")
    print(f"raw measurement RMSE: {raw_rmse:.3f}")
    print(f"Kalman filtered RMSE: {filtered_rmse:.3f}")
    print(f"final position estimate: {filtered[-1]:.2f} (truth {truth[-1]:.2f}), "
          f"velocity estimate: {tracker.velocity[0]:.3f}")

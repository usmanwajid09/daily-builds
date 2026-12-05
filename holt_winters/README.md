# Holt-Winters Exponential Smoothing (from scratch)

Additive Holt-Winters forecaster: level + trend + seasonality, each
updated by exponential smoothing, with multi-step forecasts and
approximate prediction intervals.

## How it works

For each new observation `y_t` with seasonal period `m`:

- Forecast: `y_hat_t = level + trend + seasonal[t mod m]`
- Level: `l_t = alpha * (y_t - s_{t-m}) + (1 - alpha) * (l_{t-1} + b_{t-1})`
- Trend: `b_t = beta * (l_t - l_{t-1}) + (1 - beta) * b_{t-1}`
- Season: `s_t = gamma * (y_t - l_t) + (1 - gamma) * s_{t-m}`

Initial level is the mean of the first season, the initial trend is the
mean change between the first two seasons, and initial seasonal factors
are the first season's deviations from its mean. If `alpha`/`beta`/
`gamma` are not given, a grid search over {0.1, 0.3, 0.5, 0.7, 0.9}
minimises in-sample one-step SSE. `forecast_interval()` widens the
95% band with `sqrt(horizon)` using the residual standard deviation.

## Usage

```bash
python holt_winters/demo.py
pytest tests/test_holt_winters.py
```

## Example output

```
Train: 48 points, seasonal period: 12
Chosen params: alpha=0.1, beta=0.1, gamma=0.5
Final level: 73.87, trend: 0.504/period, residual std: 1.54
12-step forecast MAE on held-out data: 1.18
95% intervals cover 12/12 held-out points
Forecast: [74.0, 78.9, 83.8, 86.5, 85.3, 81.7, 77.6, 72.6, 69.3, 68.1, 71.6, 75.3]
Actual:   [75.0, 79.6, 84.1, 86.4, 82.5, 81.0, 76.3, 71.5, 68.9, 70.7, 69.0, 76.0]
```

Only numpy and the Python standard library are used.

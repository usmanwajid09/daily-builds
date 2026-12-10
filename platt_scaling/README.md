# Platt Scaling

Calibrates raw classifier scores into probabilities by fitting
`P(y=1) = sigmoid(a * score + b)` with Newton's method (Platt, 1999),
using Platt's smoothed targets so separable scores stay finite.

- API: `fit(scores, y)`, `transform` (P(y=1)), `predict_proba` ((n, 2)),
  `predict`, `metrics`; attributes `coef_`, `intercept_`, `n_iter_`.
  Module helpers: `brier_score`, `log_loss`, `expected_calibration_error`.
- Run: `python platt_scaling/demo.py` · Tests: `pytest tests/test_platt_scaling.py`

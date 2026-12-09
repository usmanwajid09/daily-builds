# LARS Regression

Least Angle Regression (Efron et al.): builds the piecewise-linear
coefficient path by moving active coefficients in the equiangular
direction until the next predictor ties in correlation.

- API: `fit`, `predict`, `score`; attributes `coef_`, `intercept_`,
  `coef_path_` (p x steps+1), `alphas_`, `active_set_`.
  `n_nonzero_coefs` truncates the path early.
- Run: `python lars_regression/demo.py` · Tests: `pytest tests/test_lars_regression.py`

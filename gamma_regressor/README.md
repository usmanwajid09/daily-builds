# Gamma Regressor

Gamma GLM with a log link, fitted by IRLS, for strictly positive skewed
targets (claim sizes, waiting times, prices). Mean is `exp(X @ coef +
intercept)`; variance is proportional to the squared mean.

- API: `fit`, `predict` (always positive), `score` (R^2), `deviance`
  (mean Gamma deviance); attributes `coef_`, `intercept_`, `dispersion_`,
  `n_iter_`. Optional L2 `alpha` on the coefficients.
- Run: `python gamma_regressor/demo.py` · Tests: `pytest tests/test_gamma_regressor.py`

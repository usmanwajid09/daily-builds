# Tweedie Regressor

Tweedie GLM by IRLS: `Var(y) = phi * mu**power` — 0 Gaussian,
1<p<2 compound Poisson, 2 Gamma, 3 inverse Gaussian (power 1 excluded).
Log link for power > 0, so predictions are strictly positive.

- API: `fit`, `predict`, `score`, plus `tweedie_deviance(y, mu, power)`;
  attributes `coef_`, `intercept_`, `deviance_`, `n_iter_`.
- Run: `python tweedie_regressor/demo.py` · Tests: `pytest tests/test_tweedie_regressor.py`

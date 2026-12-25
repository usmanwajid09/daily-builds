# quantile_regression

Linear quantile regression in numpy: fit the conditional median
(`tau=0.5`), 90th percentile, or any quantile in between, instead of
the conditional mean. Robust to outliers, and fitting several taus
gives a prediction band that can widen where the data spreads out.

The fit minimises the pinball loss by iteratively reweighted least
squares (IRLS) with an annealed smoothing constant, starting from
OLS and keeping the coefficients with the best true pinball loss.

## API

- `QuantileRegressor(tau=0.5, fit_intercept=True, max_iter=200, tol=1e-10)`
  with `.fit(X, y)`, `.predict(X)`, `.score(X, y)` (mean pinball loss)
  and fitted attributes `coef_`, `intercept_`, `loss_`, `n_iter_`.
  `X` may be 1-D (single feature) or 2-D.
- `fit_quantiles(X, y, taus)` → `{tau: QuantileRegressor}`.
- `pinball_loss(y_true, y_pred, tau)` — mean pinball loss.

`tau` outside `(0, 1)`, non-finite or mismatched data, predicting
before fitting, and feature-count mismatches raise `ValueError`.
Independently fitted quantiles can occasionally cross on sparse
data; that is a known property of the estimator.

## Demo

```bash
python quantile_regression/demo.py
```

## Tests

```bash
python -m pytest tests/test_quantile_regression.py -q
```

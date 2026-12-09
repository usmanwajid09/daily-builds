# Orthogonal Matching Pursuit

Greedy sparse regression: repeatedly add the predictor most correlated
with the residual, then refit OLS on the active set so the residual
stays orthogonal to all selected predictors.

- API: `fit`, `predict`, `score`; `n_nonzero_coefs` / `tol` stopping,
  attributes `coef_`, `intercept_`, `active_set_`, `residual_norms_`.
- Run: `python orthogonal_matching_pursuit/demo.py` · Tests: `pytest tests/test_orthogonal_matching_pursuit.py`

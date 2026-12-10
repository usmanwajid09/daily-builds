# Regressor Chain

Multioutput regression as a chain of ridge models (Read et al., 2011):
each target is predicted from the features plus the earlier targets in
the chain (true values when fitting, predicted values when predicting),
exploiting correlations between outputs.

- API: `fit(X, Y)`, `predict` ((n, n_targets)), `score` (mean R^2 across
  targets); `alpha` ridge penalty, `order` chain permutation.
  Attributes `order_`, `coefs_`, `intercepts_`, `n_targets_`.
- Run: `python regressor_chain/demo.py` · Tests: `pytest tests/test_regressor_chain.py`

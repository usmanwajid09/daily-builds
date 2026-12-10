# Elastic Net CV

Elastic Net regression by coordinate descent on internally standardised
features, with K-fold cross-validation over `alphas` (and over `l1_ratio`
when a grid is given). Coefficients are reported on the original scale.

- API: `fit`, `predict`, `score` (R^2); attributes `coef_`, `intercept_`,
  `best_alpha_`, `best_l1_ratio_`, `cv_results_`, `n_iter_`.
- Run: `python elastic_net_cv/demo.py` · Tests: `pytest tests/test_elastic_net_cv.py`

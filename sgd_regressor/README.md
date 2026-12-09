# SGD Regressor

Linear regression by stochastic gradient descent: squared or Huber
loss, L2 penalty, constant / invscaling / optimal learning-rate
schedules, optional early stopping, internal standardisation.

- API: `fit`, `predict`, `score`; attributes `coef_`, `intercept_`,
  `loss_history_`, `n_iter_`.
- Run: `python sgd_regressor/demo.py` · Tests: `pytest tests/test_sgd_regressor.py`

# conformal_prediction

Split conformal prediction intervals for regression, from scratch with NumPy.

Calibrate on held-out residuals to get a finite-sample corrected quantile
`qhat`; intervals are `yhat +/- qhat` and cover the truth with probability
at least `1 - alpha` under exchangeability — no distributional assumptions.

```python
from conformal_prediction import ConformalRegressor
model = ConformalRegressor(alpha=0.1).calibrate(y_cal, yhat_cal)
lower, upper = model.predict_interval(yhat_test)
print(model.coverage(y_test, yhat_test))
```

Run `python demo.py`; tests in `tests/test_conformal_prediction.py`.

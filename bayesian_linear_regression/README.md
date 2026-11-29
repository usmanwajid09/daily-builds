# Bayesian linear regression, from scratch

Bayesian linear regression with an exact Gaussian posterior — no
scikit-learn, just numpy. It places a Gaussian prior over the weights,
`w ~ N(0, alpha^-1 I)`, assumes Gaussian observation noise of precision
`beta`, and computes the posterior mean and covariance in closed form.
Predictions return a mean and a standard deviation, so uncertainty is
honest: it grows as you move away from the training data. It also
reports the log marginal likelihood (model evidence).

## Why

Ordinary least squares gives a single best line and no sense of how
sure it is. The Bayesian version gives a full distribution over
weights, a predictive interval for every new point, and a principled
model-selection score (the marginal likelihood) — the same ingredients
behind Gaussian processes and Bayesian optimisation.

## Usage

```bash
pip install -r requirements.txt
python bayesian_linear_regression/demo.py
```

```python
from bayesian_linear_regression.model import BayesianLinearRegression

model = BayesianLinearRegression(alpha=1.0, beta=4.0)
model.fit(X_train, y_train)
mean, std = model.predict(X_test, return_std=True)
model.score(X_test, y_test)  # R^2 of the predictive mean
```

## Demo output (seed 42)

The demo fits `y = 3x - 2 + noise(0.5)`:

```
Train size: 80, test size: 20
Posterior mean weights: [2.99, -2.03]
True weights: slope 3.0, intercept -2.0
Posterior std of slope: 0.0345
Log marginal likelihood: -68.70
Test R^2: 0.9895
Test RMSE: 0.5083
Mean predictive std: 0.507
95% interval coverage: 1.00
Predictive std at x=0 (inside data): 0.503
Predictive std at x=10 (far outside): 0.609
First 5 predictions: [0.918, -3.709, 3.603, -8.004, -10.591]
First 5 true values: [0.898, -3.542, 4.305, -7.885, -10.797]
```

## Run tests

```bash
python -m pytest tests/test_bayesian_linear_regression.py -v
```

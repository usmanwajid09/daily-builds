# Poisson Regression (GLM, from scratch)

Counts regression: `y_i ~ Poisson(mu_i)` with a log link,
`log(mu_i) = x_i . beta + log(exposure_i)`.

## How it works

Fitted by iteratively reweighted least squares (IRLS / Fisher scoring):

1. Start from `beta` = log of the mean count.
2. Each step: `mu = exp(X beta + log(exposure))`, weights `W = diag(mu)`,
   working response `z = eta + (y - mu)/mu - log(exposure)`.
3. Solve `(X' W X + P) beta_new = X' W z` with a tiny ridge penalty `P`
   (not applied to the intercept) for numerical stability.
4. Stop when coefficients change by less than `tol`.

`exposure` (e.g. days observed, population) enters as an offset so the
model learns a *rate* per unit exposure. `predict_rate()` returns that
rate (mu with exposure = 1).

Goodness of fit is the Poisson **deviance**
`D = 2 * sum(y log(y/mu) - (y - mu))`, and `score()` is a pseudo R²
(`1 - deviance / null deviance` against an intercept-only model).

## Usage

```bash
python poisson_regression/demo.py
pytest tests/test_poisson_regression.py
```

## Example output

```
Samples: 500, IRLS iterations: 6
True coefs: intercept=0.50, x0=0.80, x1=-0.40
Fitted: intercept=0.505, coefs=[0.768, -0.436]
Mean observed count: 2.92, mean predicted: 2.92
Deviance: 583.1
Pseudo R^2: 0.653
First 5 observed: [7, 1, 0, 2, 1], predicted: [4.85, 1.98, 0.73, 2.43, 1.63]
```

Only numpy and the Python standard library are used.

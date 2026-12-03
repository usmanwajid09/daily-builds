# ARD Regression

Automatic Relevance Determination (ARD) regression: Bayesian linear
regression with a **separate prior precision `alpha_j` per feature**,
tuned by **evidence maximisation** (type-II maximum likelihood,
MacKay's fixed-point updates). Features that explain nothing get
their precision driven to infinity, so their coefficient collapses
to exactly zero — the model prunes irrelevant features by itself,
while relevant features keep small precisions and coefficients close
to the truth. Implemented by hand with numpy only — no sklearn,
scipy or matplotlib.

## How it works

Model: `y = X w + eps`, with `eps ~ N(0, beta^-1)` and
`w_j ~ N(0, alpha_j^-1)`.

Each iteration computes the posterior over the active features,

```
Sigma = (beta X'X + diag(alpha))^-1,   m = beta Sigma X'y
```

then applies MacKay's updates:

```
gamma_j = 1 - alpha_j * Sigma_jj        (effective parameters)
alpha_j = gamma_j / m_j^2               (per-feature precision)
beta    = (n - sum(gamma)) / ||y - X m||^2   (noise precision)
```

A feature whose `alpha` exceeds `prune_threshold` (default `1e6`)
is removed from the active set and its coefficient is set to exactly
0. `X` and `y` are centred before fitting when `fit_intercept=True`
(the default) and the intercept is recovered from the means.
The log marginal likelihood (evidence) is tracked each iteration and
should rise as the precisions are tuned.

## How to run

```bash
python ard_regression/demo.py
python -m pytest tests/test_ard_regression.py
```

The demo generates 200 training points from a sparse truth
(`y = 3*x0 - 2*x2 + 1.5*x5 + noise`, 10 features, 7 of them pure
noise) and fits ARD with `prune_threshold=1e3`.

## Example output

```
True coefficients:      [ 3.   0.  -2.   0.   0.   1.5  0.   0.   0.   0. ]
Recovered coefficients: [ 3.016  0.    -2.005  0.     0.     1.503  0.     0.     0.     0.   ]

Per-feature precision alpha (large = irrelevant, pruned):
  feature 0: alpha=        0.11  coef=+3.0161  RELEVANT
  feature 1: alpha=         inf  coef=+0.0000  irrelevant
  feature 2: alpha=       0.249  coef=-2.0050  RELEVANT
  feature 3: alpha=         inf  coef=+0.0000  irrelevant
  feature 4: alpha=         inf  coef=+0.0000  irrelevant
  feature 5: alpha=       0.443  coef=+1.5026  RELEVANT
  feature 6: alpha=         inf  coef=+0.0000  irrelevant
  feature 7: alpha=         inf  coef=+0.0000  irrelevant
  feature 8: alpha=         inf  coef=+0.0000  irrelevant
  feature 9: alpha=         inf  coef=+0.0000  irrelevant

Intercept: 0.0018
Noise precision beta: 112.7 (true 1/sigma^2 = 100.0)
Log marginal likelihood: 171.55 (started at 154.81, 4 iterations)
Pruned features: [1, 3, 4, 6, 7, 8, 9]
Test R^2: 0.9991

Max |error| on relevant coefficients: 0.0161
Max |coefficient| on irrelevant features: 0.0000
```

All 7 irrelevant features are pruned to exactly zero; the 3 relevant
coefficients are recovered within 0.016 of the truth, and test R² is
0.9991.

## Tests

```bash
python -m pytest tests/test_ard_regression.py
```

12 tests, all passing. They cover fit/predict shapes, sparse
recovery (relevant coefficients close, irrelevant ~0), exact pruning
to zero, the log marginal likelihood increasing during fitting,
irrelevant precisions being far larger than relevant ones, held-out
R², noise-precision recovery, input validation (bad shapes, empty
data, mismatched lengths, non-finite values, invalid
hyperparameters), unfitted-model errors, refit repeatability, and
the `fit_intercept=False` mode.

# Mixture of Experts Regressor

Mixture of Experts regressor, implemented from scratch with numpy only.

A softmax gating network routes each input to `n_experts` linear experts,
and the prediction is the gated weighted sum of the experts' outputs.
Training is EM-style: the E-step computes responsibilities from the gating
probability times each expert's Gaussian likelihood, the M-step refits
each expert by weighted ridge regression and trains the gating network by
gradient ascent on the responsibilities, and the noise level `sigma_` is
re-estimated each round. This lets the model fit piecewise structure (for
example different slopes on different sides of the input space) that a
single straight line cannot.

## How to run

```bash
python mixture_of_experts/demo.py
```

## Example output

```
Mixture of Experts regressor (2 linear experts + softmax gate)
Train samples: 240, test samples: 60
EM iterations run: 100
Test R^2 (mixture of experts): 0.982
Test R^2 (single straight line): 0.571
Estimated noise sigma: 0.199
Expert slopes: [-0.99, 1.99]
Expert intercepts: [2.99, 0.99]
```

(The true data is slope +2 / intercept 1 on the left and slope -1 /
intercept 3 on the right; the two experts recover both regimes.)

## Usage

```python
from mixture_of_experts.model import MixtureOfExpertsRegressor

model = MixtureOfExpertsRegressor(n_experts=2, random_state=42).fit(X, y)
print(model.predict(X_test))
print(model.score(X_test, y_test))
```

## Tests

```bash
pytest tests/test_mixture_of_experts.py
```

# bayesian_optimization

Bayesian optimisation with a Gaussian-process surrogate, implemented
from scratch with numpy only — no scipy, no sklearn. A GP with an RBF
kernel models the unknown objective from the points seen so far,
giving a predicted mean and an uncertainty at any new point; the
Expected Improvement (EI) acquisition function then picks the next
point to evaluate, balancing exploitation against exploration.

- `GaussianProcess` — exact GP regression with an RBF kernel,
  Cholesky-based posterior. `predict()` returns `(mean, std)`.
- `rbf_kernel()` — squared-exponential kernel.
- `expected_improvement()` — EI over the best value seen so far, with
  an `xi` exploration parameter.
- `BayesianOptimizer` — maximises a 1-D function on `[low, high]`: a
  few random starting points, then EI-guided evaluations. Tracks every
  observation in `x_observed` / `y_observed`.
- `random_search()` — same-budget uniform-random baseline.

## Run

```bash
python bayesian_optimization/demo.py
```

## Demo output

Optimises `f(x) = sin(3x) + 0.5*cos(5x)` on `[0, 3]` — multimodal, so
greedy hill-climbing can get stuck. Both methods get 20 evaluations:

```text
Objective: f(x) = sin(3x) + 0.5*cos(5x) on [0.0, 3.0]
True maximum (dense grid): f(2.5572) = 1.4714
Bayesian optimisation: best f(2.5575) = 1.4714 after 20 evaluations
  gap to true maximum: 0.0000
Random search (same 20 evaluations): best f(2.5722) = 1.4690
  gap to true maximum: 0.0024
Bayesian optimisation finds a better point than random search with the same budget, by modelling the function instead of guessing blindly.
```

Bayesian optimisation lands within 0.0000 of the true maximum after 20
evaluations, beating random search on the same budget.

## Tests

```bash
python -m pytest tests/test_bayesian_optimization.py -v
```

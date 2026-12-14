# Nyström Approximation

Low-rank approximation of an RBF kernel matrix from a small set of
landmark points, implemented from scratch with numpy only.

## What it does

The exact RBF kernel matrix for `n` points is `n x n` — too big to build
or factor for large `n`. This maps each point to explicit features `z(x)`
such that `z(x) . z(y)` approximates the exact kernel `k(x, y)`, so a
linear model on `z` behaves like a kernel model at a fraction of the cost.

## How it works

1. Sample `m << n` landmark points from the training data.
2. Build the small `m x m` landmark kernel `W` and eigendecompose it:
   `W = U diag(eigenvalues) U^T`.
3. Embed any point as `z(x) = k(x, landmarks) @ U @ diag(1/sqrt(eigenvalues))`,
   dropping directions whose eigenvalue is numerically zero.
4. `approximate_kernel(X, Y)` returns `Z_X @ Z_Y^T`; with all points as
   landmarks this recovers the exact kernel.

## Usage

```python
from nystrom_approximation.nystrom_approximation import NystromApproximation

model = NystromApproximation(n_components=50, gamma=0.1, random_state=0)
Z = model.fit_transform(X)            # explicit features, shape (n, <=50)
K_approx = model.approximate_kernel(X)
print(model.reconstruction_error(X))  # relative Frobenius error vs exact
```

`gamma` defaults to `1 / n_features`. Invalid inputs (non-2-D data,
non-finite values, `n_components` larger than the sample count,
non-positive `gamma`) raise `ValueError` with a clear message.

## Run

```bash
python nystrom_approximation/demo.py
python -m pytest tests/test_nystrom_approximation.py -q
```

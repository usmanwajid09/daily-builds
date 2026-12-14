# Random Kitchen Sinks

Random Fourier Features approximating the RBF kernel (Rahimi & Recht,
2007), implemented from scratch with numpy only.

## What it does

Maps points to explicit random features `z(x)` whose inner product
`z(x) . z(y)` is an unbiased estimate of the RBF kernel
`exp(-gamma * ||x - y||^2)`. A linear model on `z` then approximates a
kernel machine while scaling linearly in the number of samples. Unlike
the Nyström method, the map does not depend on the data — `fit` only
needs the feature count.

## How it works

1. Sample frequencies `W ~ N(0, 2 * gamma)` per coordinate (the Fourier
   transform of the RBF kernel is Gaussian) and phases `b ~ U(0, 2*pi)`.
2. Features are `z(x) = sqrt(2 / D) * cos(x @ W + b)` for `D` features.
3. Kernel error shrinks roughly like `1 / sqrt(D)`: quadruple the
   features to halve the error.

## Usage

```python
from random_kitchen_sinks.random_kitchen_sinks import RandomKitchenSinks

model = RandomKitchenSinks(n_components=512, gamma=0.1, random_state=0)
Z = model.fit_transform(X)            # explicit features, shape (n, 512)
K_approx = model.approximate_kernel(X)
print(model.kernel_error(X))          # relative Frobenius error vs exact
```

`gamma` defaults to `1 / n_features`. `RandomFourierFeatures` is an alias
for the same class. Invalid inputs (non-2-D data, non-finite values,
non-positive `gamma`/`n_components`, transforming before fitting) raise
`ValueError` with a clear message.

## Run

```bash
python random_kitchen_sinks/demo.py
python -m pytest tests/test_random_kitchen_sinks.py -q
```

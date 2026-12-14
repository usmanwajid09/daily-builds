# HSIC Independence Test

Tests whether two variables are statistically independent using the
Hilbert-Schmidt Independence Criterion with RBF kernels, implemented
from scratch with numpy only.

## What it does

Unlike correlation, HSIC detects *any* dependence — including
non-linear relationships like `Y = X^2`, where correlation is ~0 but the
variables are clearly dependent. It returns a statistic and a
permutation p-value for the null hypothesis "X independent of Y".

## How it works

1. Build RBF kernel matrices `K` (for X) and `L` (for Y); bandwidths
   default to the median heuristic per variable.
2. Center both kernels with `H = I - 11^T / n` and compute the biased
   estimator `HSIC = trace(K H L H) / (n - 1)^2`.
3. Shuffle Y's rows `n_permutations` times, recompute HSIC each time,
   and report `p = (1 + #{shuffled >= observed}) / (1 + n_permutations)`.

1-D inputs are treated as a single feature, so plain vectors work.

## Usage

```python
from hsic_independence.hsic_independence import HSICIndependenceTest

test = HSICIndependenceTest(n_permutations=500, random_state=0).fit(x, y)
print(test.statistic_, test.p_value_)
print(test.reject_independence(alpha=0.05))
```

Or the one-liner `hsic_independence_test(x, y)` returning
`(statistic, p_value)`, and `hsic_statistic(x, y)` for the raw statistic.
Mismatched sample counts, fewer than 4 samples, non-finite values, and
non-positive bandwidths raise `ValueError`.

## Run

```bash
python hsic_independence/demo.py
python -m pytest tests/test_hsic_independence.py -q
```

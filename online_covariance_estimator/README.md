# Online Covariance Estimator

Streaming mean, covariance, and correlation via Welford's algorithm,
implemented from scratch with numpy only.

## What it does

Maintains running statistics over a stream of vectors in O(d^2) memory
without storing the data or making a second pass. Two estimators fitted
on disjoint shards merge *exactly* (Chan et al.'s parallel update), so
statistics from parallel workers or data partitions combine losslessly.

## How it works

For each new sample `x` (count `n` after including it):

1. `delta = x - mean`; then `mean += delta / n`.
2. `M2 += outer(delta, x - mean)` using the *updated* mean — the step
   that keeps the algorithm numerically stable, unlike the naive
   `E[x^2] - E[x]^2` formula.
3. Sample covariance is `M2 / (n - 1)`, population covariance `M2 / n`;
   correlation normalises the covariance by per-feature std.

Merging adds the two `M2` matrices plus a correction term
`outer(delta_mean, delta_mean) * n_a * n_b / (n_a + n_b)`.

## Usage

```python
from online_covariance_estimator.online_covariance_estimator import (
    OnlineCovarianceEstimator,
)

est = OnlineCovarianceEstimator()
for row in stream:
    est.update(row)                 # or est.update_batch(X) / partial_fit
print(est.count_, est.mean_)
print(est.covariance_)              # sample covariance (ddof=1)
print(est.correlation_)
combined = est.merge(other_shard_estimator)
```

Feature dimension is inferred from the first sample (or fixed via
`n_features=`) and enforced afterwards. Wrong dimensions, non-finite
values, reading statistics before any sample, and merging incompatible
estimators raise `ValueError`. Zero-variance features get 0 correlation
rather than NaN.

## Run

```bash
python online_covariance_estimator/demo.py
python -m pytest tests/test_online_covariance_estimator.py -q
```

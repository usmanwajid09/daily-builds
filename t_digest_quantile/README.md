# t_digest_quantile

A t-digest style streaming quantile estimator: summarises a numeric
stream as a bounded set of weighted centroids, so quantiles (p50, p95,
p99, ...) and CDF values can be estimated without storing every
observation. Tail centroids are kept small, so extreme quantiles stay
accurate. Digests from separate shards/windows can be merged.

## Usage

```python
from t_digest_quantile.t_digest_quantile import TDigest

digest = TDigest(compression=100)
digest.add_many(latencies_ms)
print(digest.quantile(0.99), digest.median(), digest.cdf(100.0))
digest.merge(other_shard_digest)
```

## API

- `TDigest(compression=100)` — higher compression = more centroids, better accuracy
- `add(x, weight=1.0)` / `add_many(values)` — feed observations
- `quantile(q)` for q in [0, 1], `median()`, `cdf(x)`
- `count`, `min`, `max`, `len(digest)` (centroid count), `centroids()`
- `merge(other)` — combine two digests in place

Invalid inputs (non-finite values, non-positive weights, q outside
[0, 1], querying an empty digest) raise `ValueError` with a clear message.

Run `python t_digest_quantile/demo.py` for a latency-percentile demo.

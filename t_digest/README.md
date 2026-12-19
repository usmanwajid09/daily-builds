# t_digest

Streaming quantile estimation (p50/p95/p99 latency and friends) with
a small set of weighted centroids — O(compression) memory regardless
of stream length, and digests merge across hosts. A scale function
keeps tail centroids tiny, so extreme quantiles stay accurate.
Standard library only.

## Usage

```python
from t_digest.t_digest import TDigest

digest = TDigest(compression=100)   # higher = more centroids, sharper
for latency_ms in stream:
    digest.add(latency_ms)          # optional weight= supported
digest.quantile(0.99)               # p99
digest.median()
digest.cdf(50.0)                    # fraction of values <= 50
digest.mean, digest.min, digest.max # exact
digest.merge(other_digest)          # fleet-wide percentiles
```

`compression` must be >= 10; values/weights must be finite with
positive weights; `q` must be in [0, 1]; querying an empty digest
raises `ValueError`.

## Demo

```bash
python t_digest/demo.py
# or: python -m t_digest.demo
```

## Tests

```bash
python -m pytest tests/test_t_digest.py -q
```

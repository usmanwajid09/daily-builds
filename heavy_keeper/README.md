# heavy_keeper

Top-k heavy hitters (most frequent items) in a stream with a small
fixed bucket array. Each bucket holds a fingerprint and counter; a
colliding item decrements the counter with probability
`decay ** -count`, so cold items are evicted fast while heavy
hitters — whose counters are large — are nearly impossible to
dislodge. Standard library only.

## Usage

```python
from heavy_keeper.heavy_keeper import HeavyKeeper

keeper = HeavyKeeper(k=10, width=1024, depth=4, decay=1.08, seed=0)
for item in stream:
    keeper.add(item)              # count= also supported
keeper.top()                      # [(item, estimated_count), ...]
keeper.estimate("some_item")      # 0 if it holds no bucket
```

Estimates are exact when buckets are uncontended and may slightly
undercount under heavy collision pressure (they are never inflated
the way Count-Min estimates are). Bad `k`/`width`/`depth`, `decay`
<= 1, non-positive counts, and `None` items raise `ValueError`.

## Demo

```bash
python heavy_keeper/demo.py
# or: python -m heavy_keeper.demo
```

## Tests

```bash
python -m pytest tests/test_heavy_keeper.py -q
```

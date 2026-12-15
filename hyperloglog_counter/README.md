# hyperloglog_counter

HyperLogLog: estimate how many **distinct** items a stream contains
using `2 ** p` one-byte registers (p=12 → 4 KB, ~1.6% standard error),
no matter how large the stream. Includes the small-range linear
counting correction, and counters merge exactly by register-wise max,
so per-shard counters combine into a global estimate.

## Usage

```python
from hyperloglog_counter.hyperloglog_counter import HyperLogLog

hll = HyperLogLog(p=12)
for visitor_id in stream:
    hll.add(visitor_id)
print(hll.estimate(), hll.count(), hll.standard_error)
hll.merge(other_shard_hll)   # same p required
```

Items may be `str`, `bytes`, or `int`. `p` outside 4..18, invalid
items, and merging mismatched precisions raise `ValueError`.

Run `python hyperloglog_counter/demo.py` for accuracy at several scales.

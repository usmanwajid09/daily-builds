# hyperloglog

Approximate distinct counting (cardinality estimation) in a few
kilobytes: each item hashes to 64 bits, the top `precision` bits pick
a register, and the register stores the longest leading-zero run seen
in the rest. A harmonic-mean estimator (with LinearCounting for small
cardinalities) turns the registers into a count. Uses numpy.

## Usage

```python
from hyperloglog.hyperloglog import HyperLogLog

hll = HyperLogLog(precision=14)     # 16384 registers, ~0.8% rel. error
for user_id in stream:
    hll.add(user_id)                # duplicates are free
hll.estimate()                      # approximate distinct count
hll.merge(other_hll)                # union; same precision/seed only
```

Precision must be an integer in [4, 18]; relative standard error is
about `1.04 / sqrt(2**precision)`. `None` items, string/bytes passed
to `add_many`, and merging mismatched sketches raise `ValueError`.

## Demo

```bash
python hyperloglog/demo.py
# or: python -m hyperloglog.demo
```

## Tests

```bash
python -m pytest tests/test_hyperloglog.py -q
```

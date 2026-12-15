# counting_bloom_filter

A counting Bloom filter: probabilistic set membership where each slot
is a counter instead of a bit, so items can be **removed** and their
multiplicity estimated. Size and hash count are derived from the
expected capacity and target false-positive rate; positions come from
double hashing over SHA-256.

## Usage

```python
from counting_bloom_filter.counting_bloom_filter import CountingBloomFilter

bloom = CountingBloomFilter(capacity=10_000, error_rate=0.01)
bloom.add("user-7", count=5)
"user-7" in bloom                 # True (no false negatives)
bloom.count_estimate("user-7")    # >= actual count, usually exact
bloom.remove("user-7", count=5)
bloom.false_positive_rate()       # current estimated FP probability
```

Items may be `str`, `bytes`, or `int`. Removing an item more times
than it appears present raises `ValueError` instead of corrupting
shared counters.

Run `python counting_bloom_filter/demo.py` for a demo.

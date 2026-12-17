# blocked_bloom_filter

A blocked Bloom filter from scratch: a Bloom filter laid out in
cache-line-sized blocks, using only the Python standard library.

A plain Bloom filter scatters its `k` hash positions across the whole bit
array, so every lookup touches `k` random cache lines. Here the item is
first hashed to one block (512 bits = one 64-byte cache line by default)
and all `k` bits are set/tested inside that block, so each operation
touches a single cache line. The cost is a slightly higher false-positive
rate than a plain Bloom filter with the same bits, because blocks fill
unevenly (see the demo: 1.35% measured against a 1% plain-Bloom target).

No false negatives, false positives possible, and no deletion (clearing a
bit could clear another item's bit). `from_capacity` sizes the filter for
an expected item count and target error rate using the standard Bloom
formulas, rounded up to whole blocks.

Items may be `str`, `int` or `bytes` (kept distinct: `1`, `"1"` and `b"1"`
are different items).

## Usage

```python
from blocked_bloom_filter.blocked_bloom_filter import BlockedBloomFilter

filt = BlockedBloomFilter.from_capacity(5000, false_positive_rate=0.01)
# or: BlockedBloomFilter(num_blocks=256, bits_per_block=512, num_hashes=7)

filt.insert("url-42")
filt.insert_many(["url-43", "url-44"])

"url-42" in filt             # True
filt.contains("other")       # False (probably; ~1% false positives)
len(filt)                    # 3 (insert calls, duplicates included)
filt.fill_ratio()            # fraction of bits set
filt.false_positive_estimate()
```

## Demo

```
$ python -m blocked_bloom_filter.demo
Sized for 5000 items at 1% target: 94 blocks x 512 bits, 7 hashes/item
Inserted 5000 items; fill ratio 0.515 (24799/48128 bits set)
Members found: 5000/5000 (false negatives must be 0)
False positives: 269/20000 = 1.3450% (estimate 0.9644%)
```

## Tests

```
$ python -m pytest tests/test_blocked_bloom_filter.py -q
32 passed
```

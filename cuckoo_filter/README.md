# cuckoo_filter

A cuckoo filter from scratch: approximate set membership **with deletion**,
using only the Python standard library.

Each item is reduced to a short fingerprint stored in one of two candidate
buckets — the first from hashing the item, the second by XOR-ing the first
bucket index with a hash of the fingerprint. When both buckets are full,
insertion kicks a random fingerprint to its alternate bucket, repeating up
to `max_kicks` times; a fingerprint that still cannot be placed goes to a
small overflow stash that lookups also check, so inserted items are never
silently lost. Lookup checks both buckets: absent fingerprint means the
item is definitely not in the set (no false negatives); present means it
probably is, with a false-positive rate of about
`2 * bucket_size / 2**fingerprint_bits`.

Items may be `str`, `int` or `bytes` (kept distinct: `1`, `"1"` and `b"1"`
are different items).

## Usage

```python
from cuckoo_filter.cuckoo_filter import CuckooFilter

filt = CuckooFilter(num_buckets=1024, bucket_size=4, fingerprint_bits=12)
filt.insert("user-42")
filt.insert_many(["user-43", "user-44"])

"user-42" in filt        # True
filt.contains("ghost")   # False (probably; ~0.2% false positives)
filt.delete("user-42")   # True -- deletion is supported, unlike Bloom
len(filt)                # 2
filt.load_factor()       # fraction of bucket slots occupied
filt.false_positive_estimate()
```

Only delete items known to have been inserted: deleting a false positive
can remove another item's fingerprint.

## Demo

```
$ python -m cuckoo_filter.demo
Inserted 3000 items into capacity 4096 (load factor 0.732, stash 0)
Members found: 3000/3000 (false negatives must be 0)
False positives: 34/20000 = 0.1700% (estimate 0.1953%)
Deleted 500 items; remaining members found: 2500/2500, len now 2500
```

## Tests

```
$ python -m pytest tests/test_cuckoo_filter.py -q
28 passed
```

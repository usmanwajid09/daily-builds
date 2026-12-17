# vacuum_filter

A vacuum filter from scratch (Wang et al., 2019): a cuckoo-style
approximate set with deletion, tuned for locality and high load, using
only the Python standard library.

Two ideas distinguish it from a plain cuckoo filter, both implemented here:

- **Restricted alternate range** — a fingerprint's alternate bucket lies
  within `alt_range` buckets of its first bucket (default 256, a large
  range for even spreading), so both candidate buckets sit in the same
  region of memory and lookups touch fewer cache lines.
- **Semi-sorted, load-aware buckets** — fingerprints inside a bucket are
  kept sorted, and insertion prefers the less-loaded candidate bucket
  before resorting to cuckoo kicks, reaching high load factors cleanly.

Only fingerprints are stored; deletion removes one matching fingerprint;
there are no false negatives; the false-positive rate is about
`2 * bucket_size / 2**fingerprint_bits`. A fingerprint that cannot be
placed after `max_kicks` displacements goes to a small overflow stash that
lookups also check, so inserted items are never silently lost.

Items may be `str`, `int` or `bytes` (kept distinct: `1`, `"1"` and `b"1"`
are different items).

## Usage

```python
from vacuum_filter.vacuum_filter import VacuumFilter

filt = VacuumFilter(num_buckets=1024, bucket_size=4,
                    fingerprint_bits=12, alt_range=256)
filt.insert("session-42")
filt.insert_many(["session-43", "session-44"])

"session-42" in filt     # True
filt.contains("expired")  # False (probably; ~0.2% false positives)
filt.delete("session-42")# True
len(filt)                # 2
filt.load_factor()
filt.false_positive_estimate()
```

Only delete items known to have been inserted: deleting a false positive
can remove another item's fingerprint.

## Demo

```
$ python -m vacuum_filter.demo
Inserted 3000 items into capacity 4096 (load factor 0.732, alt_range 256, stash 0)
Members found: 3000/3000 (false negatives must be 0)
False positives: 23/20000 = 0.1150% (estimate 0.1953%)
Deleted 500 items; remaining members found: 2500/2500, len now 2500
```

## Tests

```
$ python -m pytest tests/test_vacuum_filter.py -q
31 passed
```

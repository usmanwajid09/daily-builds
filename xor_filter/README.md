# xor_filter

An XOR filter from scratch (Graf & Lemire, 2020): a compact **static**
approximate set, using only the Python standard library.

The filter is built once from a fixed set of keys. Each key maps to three
slots in a fingerprint array `B` (one in each of three segments) such that
`B[h0] XOR B[h1] XOR B[h2] == fingerprint(key)`. Construction solves this
by *peeling*: repeatedly remove a key that is the only one mapping to some
slot, then fill the array in reverse peeling order. If peeling gets stuck,
construction retries with the next hash seed (`seed_used` / `attempts`
report what happened).

There are no false negatives, the false-positive rate is about
`2**-fingerprint_bits`, and memory is roughly `1.23 * fingerprint_bits`
bits per key — less than a Bloom filter at the same error rate. The trade-off:
the set is fixed at construction (no insert/delete; rebuild to change it).

Items may be `str`, `int` or `bytes`; duplicates are ignored.

## Usage

```python
from xor_filter.xor_filter import XorFilter

filt = XorFilter(["key-1", "key-2", "key-3"], fingerprint_bits=8)

"key-1" in filt                  # True
filt.contains("absent")          # False (probably; ~0.4% false positives)
len(filt)                        # 3
filt.bits_per_item()             # ~9.8 at 8 fingerprint bits
filt.false_positive_estimate()   # 2**-8
```

## Demo

```
$ python -m xor_filter.demo
Built XOR filter over 5000 keys: 6153 slots, seed 0 after 1 attempt(s)
Memory: 9.84 bits/item
Members found: 5000/5000 (false negatives must be 0)
False positives: 85/20000 = 0.4250% (estimate 0.3906%)
```

## Tests

```
$ python -m pytest tests/test_xor_filter.py -q
22 passed
```

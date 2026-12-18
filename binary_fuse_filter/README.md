# Binary Fuse Filter

A static approximate set-membership structure (Graf & Lemire, 2022) that
uses less space than an XOR filter at the same false-positive rate.

## How it works

Each key is assigned three slots in three *consecutive segments* of a
fingerprint array. Construction solves
`B[p0] XOR B[p1] XOR B[p2] == fingerprint(key)` for every key by
*peeling* (repeatedly removing a key that is alone in one of its slots,
then filling the array in reverse order). If peeling gets stuck it
retries with a new hash seed, and adds a segment if many seeds fail.
Queries XOR the three slots and compare with the fingerprint: no false
negatives, false-positive rate about `2**-fingerprint_bits`.

The filter is static — rebuild it when the set changes. Items may be
`str`, `int` or `bytes`; duplicates are ignored.

## Usage

```python
from binary_fuse_filter.binary_fuse_filter import BinaryFuseFilter

filt = BinaryFuseFilter(["alice", "bob", "carol"], fingerprint_bits=12)
"alice" in filt        # True
"mallory" in filt      # almost certainly False
filt.bits_per_item     # space per key
```

## Run

```bash
python binary_fuse_filter/demo.py
python -m pytest tests/test_binary_fuse_filter.py -q
```

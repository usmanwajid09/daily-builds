# Ribbon Filter

A static approximate set-membership structure (Dillinger & Walzer, 2021)
that gets close to the information-theoretic space optimum:
about `(1 + overhead) * fingerprint_bits` bits per key at a
false-positive rate of about `2**-fingerprint_bits`.

## How it works

Each key defines a homogeneous linear equation over GF(2): the XOR of a
hash-chosen subset of a short window (`width` slots) of the fingerprint
array `Z` must equal the key's fingerprint. Because every equation only
touches a short window, the system is *banded*. Construction solves it
by Gaussian elimination (pivot = lowest set coefficient bit), retrying
with a new seed — and a slightly larger array if needed — when the
system is inconsistent, then back-substitutes to fill `Z`. Queries
recompute the equation and check it: no false negatives.

The filter is static — rebuild it when the set changes. Items may be
`str`, `int` or `bytes`; duplicates are ignored.

## Usage

```python
from ribbon_filter.ribbon_filter import RibbonFilter

filt = RibbonFilter(["alice", "bob", "carol"], fingerprint_bits=12)
"alice" in filt        # True
"mallory" in filt      # almost certainly False
filt.bits_per_item     # space per key
```

## Run

```bash
python ribbon_filter/demo.py
python -m pytest tests/test_ribbon_filter.py -q
```

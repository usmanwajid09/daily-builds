# quotient_filter

A quotient filter from scratch: approximate set membership **with
deletion**, using only the Python standard library.

Each item is hashed and split in two: the high `quotient_bits` select its
home slot in a table of `2**quotient_bits` slots, and the low
`remainder_bits` are stored there (probing forward on collisions). A
non-member matches a stored remainder with probability roughly
`load_factor / 2**remainder_bits`; members are always found.

This is a simplified educational variant of the Bender et al. design: the
canonical filter encodes each entry's quotient implicitly in its position
within a run of remainders (occupied / continuation / shifted metadata
bits), while here the quotient is kept in an explicit metadata array. That
costs a few extra bits per entry but makes deletion exact — backward-shift
deletion keeps probe chains intact, so deletes never introduce false
negatives. Inserts are refused with `RuntimeError` past `max_load_factor`
(default 0.9) instead of silently degrading.

Items may be `str`, `int` or `bytes` (kept distinct: `1`, `"1"` and `b"1"`
are different items).

## Usage

```python
from quotient_filter.quotient_filter import QuotientFilter

filt = QuotientFilter(quotient_bits=12, remainder_bits=8)  # 4096 slots
filt.insert("record-42")
filt.insert_many(["record-43", "record-44"])

"record-42" in filt      # True
filt.contains("missing") # False (probably; ~0.3% false positives at 73% load)
filt.delete("record-42") # True
len(filt)                # 2
filt.load_factor()
filt.false_positive_estimate()
```

## Demo

```
$ python -m quotient_filter.demo
Inserted 3000 items into 4096 slots (load factor 0.732)
Members found: 3000/3000 (false negatives must be 0)
False positives: 57/20000 = 0.2850% (estimate 0.2861%)
Deleted 500 items; remaining members found: 2500/2500, len now 2500
```

## Tests

```
$ python -m pytest tests/test_quotient_filter.py -q
27 passed
```

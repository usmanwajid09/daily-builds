# Minimal Perfect Hash

A hash function that maps a fixed set of `n` keys **bijectively** onto
`0 .. n-1` — exactly one slot per key, no collisions, no wasted space.
Ideal for static lookup tables (keywords, fixed dictionaries) indexed
directly by `hash(key)`.

## How it works

CHD-style displacement search (Belazzougui, Botelho & Dietzfelbinger,
2009): keys are split into buckets of average size `avg_bucket_size`
(lambda). Buckets are placed largest-first; for each bucket a small
integer *displacement* `d` is searched such that the positions
`mix(hash(key) XOR d * C) mod n` are distinct and land on free slots.
Only one displacement per bucket is stored — a few bits per key. (The
displacement re-seeds a strong integer mixer instead of CHD's linear
placement, which is what makes a truly minimal table, load factor
exactly 1.0, practical with this simple search.)

Lookup of a non-member returns an arbitrary in-range value, as with any
perfect hash function; pair with a fingerprint array if you need
membership testing. Items may be `str`, `int` or `bytes`; duplicates
are ignored.

## Usage

```python
from minimal_perfect_hash.minimal_perfect_hash import MinimalPerfectHash

mph = MinimalPerfectHash(["def", "class", "return", "if", "else"])
mph.hash("return")        # some value in 0..4, unique per keyword
mph.verify(["def", "class", "return", "if", "else"])  # True
```

## Run

```bash
python minimal_perfect_hash/demo.py
python -m pytest tests/test_minimal_perfect_hash.py -q
```

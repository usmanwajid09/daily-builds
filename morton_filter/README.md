# Morton Filter

A dynamic approximate set (Breslow & Jayasena, 2018): unlike Bloom, XOR
or ribbon filters it supports **insert, delete and approximate
counting**, by storing a short fingerprint plus a small counter per
slot instead of the key itself (a compressed counting quotient filter).

## How it works

The table is split into blocks of slots. A key hashes to a home block
and a fingerprint; its slot may live in the home block or the next
`window_blocks - 1` blocks, and each slot records its displacement from
its home block so entries can be *relocated* safely when a window is
full. Insert increments the counter if the fingerprint is already
present, else takes an empty slot in the window, else relocates a
resident entry that can still move, else returns `False`. Delete
decrements and frees the slot at zero. Counting is approximate:
fingerprint collisions merge counters and counters saturate.

This is a simplified version (explicit displacement bits instead of the
original compressed metadata), but it is correct: no false negatives
for keys whose insert returned `True` and that were not deleted.
Items may be `str`, `int` or `bytes`.

## Usage

```python
from morton_filter.morton_filter import MortonFilter

filt = MortonFilter(capacity=2048, fingerprint_bits=12)
filt.insert("session-1")
filt.insert("session-1")
filt.count("session-1")   # 2
filt.delete("session-1")
"session-1" in filt       # True (one left)
```

## Run

```bash
python morton_filter/demo.py
python -m pytest tests/test_morton_filter.py -q
```

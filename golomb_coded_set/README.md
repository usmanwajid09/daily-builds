# Golomb-Coded Set

A static approximate set stored as a single Golomb-Rice coded
bitstream — the structure behind Bitcoin's BIP 158 compact block
filters. About `p + 2` bits per key at a false-positive rate of about
`2**-p`.

## How it works

1. Hash every key into `[0, n * 2**p)` and sort the values. The gaps
   between consecutive values are geometrically distributed with mean
   `2**p`, which Golomb coding compresses near-optimally.
2. Encode each gap with Golomb-Rice coding (parameter `p`): quotient
   in unary, low `p` bits verbatim, packed into real `bytes`.
3. To query, hash the key and decode the stream until reaching or
   passing its value; present iff some decoded value matches exactly.

No false negatives. Items may be `str`, `int` or `bytes`; duplicates
are ignored. Queries decode from the start of the stream, so this
suits small-to-medium sets or infrequent queries.

## Usage

```python
from golomb_coded_set.golomb_coded_set import GolombCodedSet

gcs = GolombCodedSet(["alice", "bob", "carol"], p=12)
"alice" in gcs         # True
"mallory" in gcs       # almost certainly False
gcs.bits_per_item      # encoded bits per key
gcs.to_bytes()         # the packed bitstream
```

## Run

```bash
python golomb_coded_set/demo.py
python -m pytest tests/test_golomb_coded_set.py -q
```

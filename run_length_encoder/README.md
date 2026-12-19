# run_length_encoder

Run-length encoding (RLE) for strings and bytes. Standard library
only.

## How it works

Each maximal run of one repeated value becomes a `(value, count)`
pair: `"aaabbb"` → `[("a", 3), ("b", 3)]`. `encode`/`decode` work on
both `str` (values are characters) and `bytes` (values are ints
0–255). `encode_to_bytes` gives the packed form — alternating
count/value bytes, runs over 255 split into several pairs — and
`decode_from_bytes` inverts it. RLE shines on long runs and expands
alternating data; `analyze` reports the packed-size ratio so both
cases are visible.

## Usage

```python
from run_length_encoder.run_length_encoder import encode, decode, encode_to_bytes

encode("aaabbb")          # [('a', 3), ('b', 3)]
decode([("a", 3)])        # 'aaa'
encode_to_bytes(b"aaa")   # b'\x03a'
```

Non-str/bytes input, malformed pairs (bad counts, multi-character
values, mixed str/byte values), and odd-length packed data raise
`ValueError`.

## Demo

```bash
python run_length_encoder/demo.py
```

## Limitations

Plain RLE only — no PackBits-style literal-run escape, so alternating
data doubles in size when packed.

## Tests

```bash
python -m pytest tests/test_run_length_encoder.py -q
```

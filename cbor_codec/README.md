# cbor_codec

CBOR (RFC 8949) encoder/decoder from scratch: major types 0-7 —
unsigned/negative ints, byte strings, text strings, arrays, maps,
tags (via `Tag`), `False`/`True`/`None`, and floats. Encoding is
deterministic (shortest-form heads, float64, map keys sorted by
encoded bytes); decoding accepts float16/32/64.

## Usage

```python
from cbor_codec.cbor_codec import Tag, encode, decode

encode({"a": 1})          # b'\xa1aa\x01'
decode(bytes.fromhex("83010203"))  # [1, 2, 3]
encode(Tag(1, 1363896240))         # epoch date/time tag
```

Truncated input, trailing bytes, indefinite-length items, invalid
UTF-8, duplicate map keys, unassigned simple values and out-of-range
integers raise `ValueError`. Standard library only.

## Demo

```bash
python cbor_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_cbor_codec.py -q
```

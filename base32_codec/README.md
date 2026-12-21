# base32_codec

RFC 4648 base32 from scratch: alphabet `A-Z2-7`, `=` padding, every
5 bytes (40 bits) become 8 characters of 5 bits. A final partial
group is zero-padded and its unused characters replaced by padding,
so the only legal (data, pad) counts per block are (8,0), (2,6),
(4,4), (5,3), (7,1). The decoder enforces that exactly.

## Usage

```python
from base32_codec.base32_codec import encode, decode

encode(b"foobar")     # 'MZXW6YTBOI======'
decode("MZXW6YTBOI======")  # b'foobar'
```

Length not a multiple of 8, characters outside `A-Z2-7` (lowercase
included), misplaced padding, and illegal pad counts raise
`ValueError`. Standard library only; does not wrap `base64`.

## Demo

```bash
python base32_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_base32_codec.py -q
```

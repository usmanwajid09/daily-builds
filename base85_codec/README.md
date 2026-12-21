# base85_codec

Base85 from scratch, using the RFC 1924 / Python `base64.b85encode`
alphabet (`0-9 A-Z a-z !#$%&()*+-;<=>?@^_`{|}~`) — not Adobe ascii85.
Each 4 bytes become a big-endian 32-bit integer written as 5 base-85
digits (25% overhead vs base64's 33%). A final partial group of *n*
bytes is zero-padded, encoded, and truncated to *n+1* characters;
decoding pads with the largest digit (`~`). No `=` padding.

## Usage

```python
from base85_codec.base85_codec import encode, decode

encode(b"hello world")   # 'Xk~0{Zy<MXa%^M'
decode("Xk~0{Zy<MXa%^M") # b'hello world'
```

Invalid characters, a length ≡ 1 (mod 5), and groups whose value
exceeds 2³²−1 (possible since 85⁵ > 2³²) raise `ValueError`.
Standard library only; the core transform does not wrap `base64`.

## Demo

```bash
python base85_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_base85_codec.py -q
```

# base58_codec

Base58 from scratch with the Bitcoin alphabet
(`123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz`),
which omits the ambiguous `0`, `O`, `I`, `l`. The byte string is one
big-endian integer repeatedly divided by 58 — no padding, no fixed
group size. Leading zero bytes, which that conversion would lose,
are preserved as leading `1` characters.

## Usage

```python
from base58_codec.base58_codec import encode, decode

encode(b"hello world")    # 'StV1DL6CwTryKyV'
decode("StV1DL6CwTryKyV")  # b'hello world'
encode(b"\x00\x00hello")   # '11Cn8eVZg'
```

Characters outside the alphabet raise `ValueError` with the position.
Standard library only.

## Demo

```bash
python base58_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_base58_codec.py -q
```

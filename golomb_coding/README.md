# golomb_coding

Golomb and Rice coding for non-negative integers — the entropy code
behind FLAC and JPEG-LS, ideal for geometric data (small values
common, large values rare). Quotient in unary, remainder in
truncated binary; Rice coding is the `m = 2**k` special case.
Standard library only.

## Usage

```python
from golomb_coding.golomb_coding import (
    encode, decode, encode_to_bytes, decode_bytes, suggest_m)

encode_value(42, 10)            # '11110010'
bits = encode([0, 1, 2, 10, 42], 10)
decode(bits, 10)                # [0, 1, 2, 10, 42]

packed = encode_to_bytes([0, 1, 2, 10, 42], 10)   # MSB-first, padded
decode_bytes(packed, 10, 5)     # count needed to skip padding

suggest_m(20)                   # 14  (optimal m is about 0.69 * mean)
```

Negative values, `m < 1`, non-integer inputs, invalid bit
characters, and truncated bitstrings all raise `ValueError`.

## Demo

```bash
python golomb_coding/demo.py
```

## Tests

```bash
python -m pytest tests/test_golomb_coding.py -q
```

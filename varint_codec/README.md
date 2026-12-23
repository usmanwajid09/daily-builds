# varint_codec

LEB128 varint codec from scratch, protobuf-style: unsigned 64-bit
values at 7 bits per byte (least-significant group first), signed
values via zigzag mapping so small magnitudes of either sign stay
short. Single values, concatenated sequences, and an
`encoded_length` helper.

## Usage

```python
from varint_codec.varint_codec import (
    encode_unsigned, decode_unsigned, encode_signed, decode_signed,
    encode_list, decode_list, encoded_length)

encode_unsigned(300).hex()        # 'ac02' (protobuf docs example)
decode_unsigned(b'\xac\x02')      # (300, 2)
encode_signed(-1).hex()           # '01'  (zigzag)
encode_list([3, 270, 86942]).hex()  # '038e029ea705'
decode_list(bytes.fromhex('038e029ea705'))  # [3, 270, 86942]
encoded_length(300)               # 2
```

Overflow past 64 bits, truncated input, and non-canonical overlong
encodings (e.g. `80 00` for 0) raise `ValueError`; pass
`allow_noncanonical=True` to a decoder to accept overlong forms.
Standard library only.

## Demo

```bash
python varint_codec/demo.py
```

## Tests

```bash
python -m pytest tests/test_varint_codec.py -q
```

# delta_encoder

Delta + zigzag + varint encoding for integer sequences. Standard
library only.

## How it works

Slowly-changing sequences (timestamps, sensor readings, sorted ids)
compress in three steps — the stack Protocol Buffers and columnar
formats use. **Delta**: store the first value, then each difference.
**Zigzag**: map signed ints to unsigned (`0,-1,1,-2,2 → 0,1,2,3,4`)
so small magnitudes stay small. **Varint**: 7 bits per byte,
little-endian groups, high bit set on all but the last byte, so
values under 128 take one byte. `encode_sequence` prefixes the
element count as a varint, letting `decode_sequence` reject
truncated or trailing data.

## Usage

```python
from delta_encoder.delta_encoder import encode_sequence, decode_sequence

data = encode_sequence([1700000000, 1700000060, 1700000121])
decode_sequence(data)  # [1700000000, 1700000060, 1700000121]
```

Non-integer values (including bools), negative varint/zigzag-decode
inputs, and truncated or trailing sequence bytes raise `ValueError`.

## Demo

```bash
python delta_encoder/demo.py
```

## Limitations

Best on sorted or slowly-changing data; random large ints gain
little over fixed-width storage. Python ints are unbounded, so
varints here have no 64-bit cap.

## Tests

```bash
python -m pytest tests/test_delta_encoder.py -q
```

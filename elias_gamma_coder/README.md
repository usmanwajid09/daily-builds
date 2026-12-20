# elias_gamma_coder

Elias gamma coding for positive integers. Standard library only.

## How it works

Write `floor(log2 n)` zero bits, then `n` in binary: `1 -> 1`,
`2 -> 010`, `5 -> 00101`. The leading zeros announce the payload
length, so codewords concatenate with no separators and small values
(the common case in inverted-index posting gaps) cost 1-5 bits.

## Usage

```python
from elias_gamma_coder.elias_gamma_coder import encode_sequence, decode_sequence

bits = encode_sequence([1, 2, 5, 100])
decode_sequence(bits)  # [1, 2, 5, 100]
```

Zero, negatives, non-integers (including bools), non-bit characters
and truncated codewords raise `ValueError`.

## Demo

```bash
python elias_gamma_coder/demo.py
```

## Limitations

Positive integers only (shift or zigzag signed data first); large
values cost about `2*log2 n` bits, so delta/golomb variants win when
values are uniformly large.

## Tests

```bash
python -m pytest tests/test_elias_gamma_coder.py -q
```

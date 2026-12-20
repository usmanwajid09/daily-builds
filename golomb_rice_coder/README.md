# golomb_rice_coder

Golomb and Rice coding for non-negative integers — optimal for
geometrically distributed values (event gaps, prediction residuals,
run lengths). Value `n` with parameter `m`: quotient `n // m` in
unary, remainder `n % m` in truncated binary. Rice coding is the
`m = 2**k` case (FLAC, JPEG-LS), where the remainder is the low
`k` bits. Standard library only.

## Usage

```python
from golomb_rice_coder.golomb_rice_coder import encode_values, decode_values, optimal_k

gaps = [0, 1, 0, 3, 12, 1, 0, 7]
packed, k = encode_values(gaps)              # picks optimal Rice k
assert decode_values(packed, len(gaps), k=k) == gaps
packed, m = encode_values(gaps, m=5)         # general Golomb
assert decode_values(packed, len(gaps), m=m) == gaps
```

Also `encode_value`/`decode_value`, `rice_encode`/`rice_decode`
(bitstring level), `optimal_k`, `optimal_m`, and `average_bits`.
Negative values, bad `k`/`m`, giving both parameters, and truncated
bitstreams raise `ValueError`. Decoding needs the value count —
the packed stream carries no terminator.

## Demo

```bash
python golomb_rice_coder/demo.py
```

## Tests

```bash
python -m pytest tests/test_golomb_rice_coder.py -q
```

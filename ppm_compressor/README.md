# ppm_compressor

Prediction by Partial Matching: each byte is predicted from counts
in the longest context (previous `order` bytes, default 3),
escaping to shorter contexts when the byte was never seen there and
finally to a uniform order -1 model. Escape probability is PPM
method A, `D / (T + D)` for `D` distinct bytes seen `T` times in
the context, and bytes already ruled out by a higher context are
excluded from lower ones.

Probabilities drive a 32-bit Witten-Neal-Cleary arithmetic coder,
so output size tracks the predicted bits/byte. The model is
adaptive and mirrored exactly by the decoder; the stream is just a
`PPM1` header (magic, order, length) plus the coded payload.
Standard library only.

## Usage

```python
from ppm_compressor.ppm_compressor import compress, decompress, evaluate

packed = compress(b"the quick brown fox ... " * 30, order=3)
assert decompress(packed) == b"the quick brown fox ... " * 30
evaluate(b"abcabcabc" * 100)["ppm_bits_per_byte"]  # well under order-0
```

Bad magic, truncated streams, and orders outside [0, 8] raise
`ValueError`; non-bytes input raises `TypeError`.

## Demo

```bash
python ppm_compressor/demo.py
```

## Tests

```bash
python -m pytest tests/test_ppm_compressor.py -q
```

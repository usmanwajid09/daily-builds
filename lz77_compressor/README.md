# lz77_compressor

LZ77 dictionary compression with an exact compress/decompress
round-trip. Standard library only.

## How it works

The encoder slides a window (default 4096 bytes) over the input and
emits tokens `(offset, length, next_byte)`: copy `length` bytes from
`offset` bytes back in the already-decoded output — overlapping
copies are allowed, so runs encode compactly — then emit the literal
`next_byte`. `(0, 0, b)` is a pure literal; the final token's
`next_byte` is `None` if the input ends inside a match. This is the
dictionary half of DEFLATE/gzip, without Huffman coding. `analyze`
estimates the packed size at 3 bytes per token (12-bit offset, 4-bit
length, 8-bit literal) and reports the compression ratio.

## Usage

```python
from lz77_compressor.lz77_compressor import compress, decompress

tokens = compress(b"abababababab")
decompress(tokens)  # b'abababababab'
```

Non-bytes input, non-positive window/lookahead, and malformed tokens
(bad offsets, out-of-range literals, `None` before the last token)
raise `ValueError`.

## Demo

```bash
python lz77_compressor/demo.py
```

## Limitations

The match search is a brute-force window scan, O(n · window ·
lookahead) — fine for teaching-sized inputs, not for large files.
Tokens are returned as Python tuples, not a packed bitstream.

## Tests

```bash
python -m pytest tests/test_lz77_compressor.py -q
```

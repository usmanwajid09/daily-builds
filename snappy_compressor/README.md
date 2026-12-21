# snappy_compressor

Snappy-style block compression: a varint preamble with the
uncompressed length, then literal and copy elements selected by
the low two tag bits (literal `00`, copy-1 `01`, copy-2 `10`,
copy-4 `11`, the last decoded but not emitted). Matches are found
with a hash table of 4-byte sequences and extended greedily;
overlapping copies are allowed, so runs and repeated patterns
compress hard while incompressible data only grows by the literal
tag overhead. Standard library only.

## Usage

```python
from snappy_compressor.snappy_compressor import compress, decompress

packed = compress(b"abcabcabcabc" * 100)
assert decompress(packed) == b"abcabcabcabc" * 100
```

Non-bytes input raises `TypeError`. Empty, truncated, or corrupt
blocks (bad offsets, length mismatch, overlong varints) raise
`ValueError` with a message naming the problem.

## Demo

```bash
python snappy_compressor/demo.py
```

## Tests

```bash
python -m pytest tests/test_snappy_compressor.py -q
```

# lzw_compressor

LZW (Lempel-Ziv-Welch) compression for bytes: the encoder greedily
emits codes for the longest dictionary strings it knows, adding
each emitted string plus the next byte as a new entry. The decoder
rebuilds the same dictionary from the code stream alone, including
the KwKwK case where a code names the entry about to be created.

Codes are packed with a variable width that grows with the
dictionary (9 bits at first) behind a 4-byte big-endian code count.
The dictionary freezes at `max_dict_size` entries (default 65536)
instead of growing without bound. Standard library only.

## Usage

```python
from lzw_compressor.lzw_compressor import compress, decompress, lzw_encode

packed = compress(b"abcabcabcabc" * 100)
assert decompress(packed) == b"abcabcabcabc" * 100
lzw_encode(b"ABABABAB")   # [65, 66, 256, 258, 66]
```

Non-bytes input raises `TypeError`; invalid codes (negative, a
first code above 255, a code beyond the dictionary), truncated
packed data, and a too-small `max_dict_size` raise `ValueError`.

## Demo

```bash
python lzw_compressor/demo.py
```

## Tests

```bash
python -m pytest tests/test_lzw_compressor.py -q
```

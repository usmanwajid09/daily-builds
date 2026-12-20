# lz78_compressor

LZ78 dictionary compression for bytes. The input is parsed into the
longest phrases already in a growing dictionary; each emitted token
is `(dictionary_index, next_byte)` and adds `phrase + next_byte` as a
new dictionary entry, so repeated substrings become single index
references. Standard library only.

## Usage

```python
from lz78_compressor.lz78_compressor import compress, decompress, encode_tokens

tokens = encode_tokens(b"abababab")   # [(0, 97), (0, 98), (1, 98), (3, 97), (2, None)]
blob = compress(b"hello hello hello" * 100)
assert decompress(blob) == b"hello hello hello" * 100
```

`compression_stats(data)` reports original/compressed sizes, token
count, dictionary size, ratio and bits per byte. Non-bytes input,
out-of-range token indices, bad token bytes and truncated packed
streams raise `ValueError`.

## Demo

```bash
python lz78_compressor/demo.py
```

## Tests

```bash
python -m pytest tests/test_lz78_compressor.py -q
```

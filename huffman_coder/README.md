# huffman_coder

Huffman coding for bytes: an optimal prefix code built from symbol
frequencies, so frequent bytes get short codes and rare bytes long
ones, with no code a prefix of another. Average code length is
within one bit of the source entropy. Standard library only.

## Usage

```python
from huffman_coder.huffman_coder import HuffmanCoder, build_codebook

coder = HuffmanCoder().fit(b"mississippi river")
packed, bit_length = coder.encode(b"mississippi river")
assert coder.decode(packed, bit_length) == b"mississippi river"
coder.codebook            # {symbol: '010', ...}
coder.average_code_length(), coder.entropy()
```

Fitting on empty data, non-positive frequencies, encoding a symbol
absent from the codebook, and truncated/invalid bitstreams raise
`ValueError`. A single distinct symbol gets the 1-bit code `"0"`.

## Demo

```bash
python huffman_coder/demo.py
```

## Tests

```bash
python -m pytest tests/test_huffman_coder.py -q
```

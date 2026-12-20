# arithmetic_coder

Arithmetic coding for bytes: the whole message becomes a
sub-interval of [0, 1), narrowed per symbol in proportion to its
probability, and the output is a binary fraction inside the final
interval. Not limited to whole bits per symbol, so it approaches
the source entropy even for very skewed data where Huffman coding
still spends a full bit per symbol.

Integer Witten-Neal-Cleary implementation: 32-bit range, E1/E2/E3
renormalisation, pending-bits counter, explicit EOF symbol (256)
so the decoder needs no separate length. Frequencies are scaled to
a total of at most 16384 with every symbol keeping count >= 1.
Standard library only.

## Usage

```python
from arithmetic_coder.arithmetic_coder import ArithmeticCoder

coder = ArithmeticCoder().fit(b"mississippi river")
packed = coder.encode(b"mississippi river")
assert coder.decode(packed) == b"mississippi river"
coder.entropy()   # bits/symbol of the fitted model
```

Empty fit data, non-positive frequencies, encoding a symbol absent
from the model, and empty packed input raise `ValueError`;
`decode(..., max_symbols=...)` guards against corrupt streams that
never emit EOF.

## Demo

```bash
python arithmetic_coder/demo.py
```

## Tests

```bash
python -m pytest tests/test_arithmetic_coder.py -q
```

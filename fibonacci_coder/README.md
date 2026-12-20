# fibonacci_coder

Fibonacci (Zeckendorf) coding for positive integers. Standard
library only.

## How it works

Every positive integer is a unique sum of non-consecutive Fibonacci
numbers `1, 2, 3, 5, 8, ...`. The indicator bits are written
least-significant first with an extra `1` appended, so each codeword
ends in `11` and contains no other `11` (`1 -> 11`, `4 -> 1011`).
Concatenated codewords are self-delimiting, and one flipped bit
damages at most a couple of values instead of desynchronising the
stream.

## Usage

```python
from fibonacci_coder.fibonacci_coder import encode_sequence, decode_sequence

bits = encode_sequence([1, 2, 5, 100])
decode_sequence(bits)  # [1, 2, 5, 100]
```

Zero, negatives, non-integers (including bools), non-bit characters
and codewords with no terminating `11` raise `ValueError`.

## Demo

```bash
python fibonacci_coder/demo.py
```

## Limitations

Positive integers only; codewords are slightly longer than Elias
gamma for the smallest values (1 costs 2 bits, not 1) in exchange
for robustness.

## Tests

```bash
python -m pytest tests/test_fibonacci_coder.py -q
```

# matrix_chain_order

Optimal **matrix-chain multiplication order** by dynamic
programming. Matrix multiplication is associative, but the number of
scalar multiplications depends hugely on parenthesisation. Given
`dims` where matrix `i` is `dims[i] x dims[i+1]`, DP over chain
lengths tries every last split point and returns the minimum cost
plus the optimal parenthesisation (matrices named A, B, C, ...).
Standard library only.

## Usage

```python
from matrix_chain_order.matrix_chain_order import (
    matrix_chain_order, optimal_parenthesization)

matrix_chain_order([10, 30, 5, 60])        # (4500, '((AB)C)')
matrix_chain_order([30, 35, 15, 5, 10, 20, 25])
# (15125, '((A(BC))((DE)F))')  -- classic CLRS example
optimal_parenthesization([10, 20])         # 'A'  (single matrix, cost 0)
```

Fewer than 2 dimensions, non-integer or non-positive dimensions
raise `ValueError`.

## Demo

```bash
python matrix_chain_order/demo.py
```

## Tests

```bash
python -m pytest tests/test_matrix_chain_order.py -q
```

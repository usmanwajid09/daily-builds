# Chain Code Features, from scratch

Freeman chain codes with numpy only: encoding an ordered boundary,
first difference (turn angles), shape number, perimeter estimate, and
direction histogram.

## Why

A chain code compresses a pixel boundary into direction steps 0-7
(clockwise from east, in `(row, col)` image coordinates). The first
difference removes rotation by multiples of 45 degrees, and the shape
number — the smallest cyclic rotation of the first difference — also
removes the choice of starting point, so two copies of the same shape
share a shape number. Perimeter counts 1 per axial step and sqrt(2)
per diagonal step.

Boundary points must be integer `(row, col)` coordinates with
8-neighbour steps. `closed=True` includes the step back to the start
and tolerates a repeated closing point.

## Usage

```bash
python chain_code_features/demo.py
```

```python
from chain_code_features.chain_code import chain_code, shape_number, perimeter

square = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)]
codes = chain_code(square, closed=True)
print(codes, shape_number(codes), perimeter(codes))
```

## Run tests

```bash
python -m pytest tests/test_chain_code_features.py -v
```

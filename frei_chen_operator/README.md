# Frei-Chen Edge Operator, from scratch

The Frei-Chen operator with numpy only: nine orthonormal 3x3 masks
(edge, line, and average subspaces), all nine responses, subspace
energies, edge magnitude, a contrast-invariant edge ratio, and
gradient angle.

## Why

Projecting each 3x3 neighbourhood onto an orthonormal basis splits
its energy exactly between edge-like, line-like, and average content.
The edge-energy fraction is therefore a normalised edge measure in
`[0, 1]`: a faint step and a strong step score the same, which a raw
gradient magnitude cannot do.

Masks are applied by correlation with replicate padding, so maps keep
the input shape. Angle: 0 = intensity increasing rightward,
`pi/2` = increasing downwards.

## Usage

```bash
python frei_chen_operator/demo.py
```

```python
import numpy as np
from frei_chen_operator.frei_chen import edge_magnitude, edge_ratio

image = np.zeros((60, 80)); image[15:45, 25:60] = 1.0
print(edge_magnitude(image).max())
print(edge_ratio(image)[15, 40])   # near the top edge
```

## Run tests

```bash
python -m pytest tests/test_frei_chen_operator.py -v
```

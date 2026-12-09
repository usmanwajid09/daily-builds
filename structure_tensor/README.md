# Structure Tensor, from scratch

Local gradient-structure analysis with numpy only: Sobel gradients,
Gaussian-smoothed outer products, closed-form eigenvalues, and the
classic derived maps — Harris cornerness, Shi-Tomasi cornerness,
coherence, and dominant orientation.

## Why

The structure tensor is the maths underneath corner detection,
optical flow (Lucas-Kanade), and texture/orientation analysis. Its
eigenvalues classify every pixel: both small = flat, one large =
edge, both large = corner. Coherence measures how aligned the local
gradients are; orientation gives the dominant gradient direction.

Images are 2D grayscale arrays: float in `[0, 1]` or `uint8` in
`[0, 255]`. Eigenvalue magnitudes scale with amplitude squared;
coherence and orientation are amplitude-invariant.

## Usage

```bash
python structure_tensor/demo.py
```

```python
import numpy as np
from structure_tensor.structure_tensor import (
    coherence_map, eigenvalues, harris_response, structure_tensor)

image = np.load("photo_gray.npy")        # 2D grayscale array
lambda1, lambda2 = eigenvalues(*structure_tensor(image, sigma=1.5))
corners = harris_response(image, sigma=1.5, k=0.04)
coherence = coherence_map(image, sigma=1.5)   # 0..1, ~1 on straight edges
```

`sigma` is the Gaussian integration scale pooling gradient evidence.
Orientation is in radians in `(-pi/2, pi/2]`: 0 = gradients along x
(vertical edge), ±pi/2 = gradients along y (horizontal edge).

## Run tests

```bash
python -m pytest tests/test_structure_tensor.py -v
```

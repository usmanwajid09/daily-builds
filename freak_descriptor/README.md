# FREAK-style Binary Descriptor, from scratch

A simplified FREAK (Fast Retina Keypoint) descriptor with numpy only:
sampling points on concentric rings (dense at the centre, sparse at the
edge, like a retina), outer points read from a more strongly blurred
patch, and one descriptor bit per fixed pair comparison
`I(p1) > I(p2)`. Matching is Hamming distance with Lowe's ratio test.

## Why

Binary descriptors (BRIEF, ORB, FREAK) match by XOR + popcount, so they
are far faster than float descriptors like SIFT. Because only intensity
*orderings* are stored, the descriptor is unchanged by adding constant
brightness or scaling contrast by a positive factor. This version omits
FREAK's orientation estimation, so it is not rotation invariant.

Input is a 2D finite patch, at least 8x8. Default descriptor: 256 bits.

## Usage

```bash
python freak_descriptor/demo.py
```

```python
import numpy as np
from freak_descriptor.freak_descriptor import freak_descriptor, hamming_distance

patch = np.random.default_rng(0).uniform(0, 255, (64, 64))
desc = freak_descriptor(patch)
print(hamming_distance(desc, desc))  # 0
```

## Run tests

```bash
python -m pytest tests/test_freak_descriptor.py -v
```

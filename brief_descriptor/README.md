# BRIEF Binary Descriptors, from scratch

BRIEF (Calonder et al., 2010) descriptors with numpy only: 256
intensity comparisons inside a patch around each keypoint produce a
binary descriptor, matched by Hamming distance.

## Why

BRIEF showed that a descriptor can be just a string of "is this pixel
darker than that one?" answers — extremely fast to compute and match,
and invariant to monotonic brightness changes because only relative
order matters. It is the ancestor of ORB. The lessons: smooth before
comparing single pixels, sample points from a Gaussian around the
keypoint, and always use the *same* sampling pattern for descriptors
you intend to compare.

Images are 2D grayscale arrays: float in `[0, 1]` or `uint8` in
`[0, 255]`. Keypoints are `(row, col)` pairs and must fit their whole
patch inside the image.

## Usage

```bash
python brief_descriptor/demo.py
```

```python
import numpy as np
from brief_descriptor.brief import (
    compute_brief, filter_valid_keypoints, match_descriptors)

image = np.load("photo_gray.npy")        # 2D grayscale array
keypoints, _ = filter_valid_keypoints(image.shape, [(50, 60), (80, 40)])
descriptors = compute_brief(image, keypoints)   # (N, 256) uint8 bits
matches = match_descriptors(desc_a, desc_b)     # [(i, j, hamming), ...]
```

`generate_sampling_pattern(n_bits, patch_size, seed)` builds a
reproducible pattern; `pack_descriptors` packs bits into bytes;
matching cross-checks mutual nearest neighbours by default.

## Run tests

```bash
python -m pytest tests/test_brief_descriptor.py -v
```

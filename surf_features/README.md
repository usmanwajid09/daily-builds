# SURF Features

SURF-style blob features from scratch with numpy: integral image, box-filter Hessian-determinant detection across scales with 3D non-maximum suppression, Haar-wavelet orientation assignment, and 64-D L2-normalised descriptors.

## Usage

```python
from surf_features import extract_features
keypoints, descriptors = extract_features(image, threshold=100)
# keypoints: (y, x, scale, response, orientation); descriptors: (N, 64)
```

## Demo

```bash
python surf_features/demo.py
```

## Tests

```bash
python -m pytest tests/test_surf_features.py -q
```

Numpy only; no OpenCV/scipy. Inputs are validated and raise `ValueError` with a clear message on bad shapes, non-finite values or out-of-range parameters.

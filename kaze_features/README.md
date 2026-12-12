# kaze_features

A **simplified, educational KAZE-like** feature detector — not a faithful
reimplementation of KAZE (Alcantarilla et al.) and not a drop-in replacement
for OpenCV's `KAZE`. What it does share with the real algorithm:

- a **nonlinear diffusion scale space** (Perona–Malik conductance
  `1/(1+(|∇I|/κ)²)`) instead of Gaussian blur, so edges survive to coarser
  levels;
- a **Hessian-determinant response** `Lxx·Lyy − Lxy²` at each level;
- **non-maximum suppression** in 3×3 space and against adjacent scales;
- a gradient-orientation histogram descriptor (4×4 cells × 8 bins = 128-D,
  L2-normalised with 0.2 clipping, SIFT-style).

What it omits: additive operator splitting, contrast-factor estimation,
proper evolution times / scale-normalised derivatives, sub-pixel keypoint
refinement, dominant-orientation assignment and M-SURF descriptors. Expect
the flavour of KAZE, not its matching quality.

## Usage

```python
from kaze_features.kaze_features import SimplifiedKAZE
result = SimplifiedKAZE(max_keypoints=200).detect_and_compute(gray_image)
result["coords"]       # (N, 2) keypoints as (y, x), strongest first
result["responses"]    # Hessian-determinant responses
result["scales"]       # scale-space level per keypoint
result["descriptors"]  # (N, 128) unit-norm descriptors
```

Lower-level pieces (`perona_malik_diffusion`, `nonlinear_scale_space`,
`hessian_response`, `detect_keypoints`, `compute_descriptors`) are importable
too. Input must be a 2-D grayscale array of at least 5×5.

Run `demo.py` for keypoints on synthetic blobs; tests live in
`tests/test_kaze_features.py`.

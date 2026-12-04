# Frangi Vesselness Filter

Frangi vesselness filter from scratch (numpy only). It detects bright
tubular structures — blood vessels, roads, cracks — in a 2D grayscale
image by analysing the local shape through the Hessian matrix.

## How it works

1. **Hessian at each scale.** For each scale `sigma`, the image is
   convolved with separable Gaussian second-derivative kernels
   (replicate padding, so flat regions stay flat) to get the Hessian
   entries `Dxx`, `Dyy`, `Dxy`, scale-normalised by `sigma**2`.
2. **Eigenvalues.** The Hessian's eigenvalues `lambda1`, `lambda2`
   (sorted so `|lambda1| <= |lambda2|`) describe the local curvature:
   along a bright tube one eigenvalue is near zero (flat along the
   tube) and the other is large and negative (curved across it).
3. **Vesselness (Frangi 1998).** From the eigenvalues:
   - blobness `Rb = |lambda1| / |lambda2|` — near 0 for a tube, near 1
     for a blob;
   - structureness `S = sqrt(lambda1^2 + lambda2^2)` — near 0 for
     flat background;
   - `vesselness = exp(-Rb^2 / (2*beta^2)) * (1 - exp(-S^2 / (2*c^2)))`,
     and 0 wherever `lambda2 >= 0` (bright structures only).
4. **Multi-scale max.** The response is computed at every scale in
   `sigmas` and the maximum is kept, so tubes of different widths are
   all detected.

## Run

```bash
python frangi_vesselness/demo.py
python -m pytest tests/test_frangi_vesselness.py -q
```

## Example

Demo on a 60×80 image with a bright horizontal vessel (rows 28–32,
cols 10–70) and a bright disc (radius 8) on a dark background,
sigmas `[1.0, 2.0, 3.0]`:

```
image: 60x80 grayscale
max vesselness: 1.0000
mean vesselness on vessel centreline: 0.9999
mean vesselness on blob centre: 0.1866
mean vesselness on background: 0.0000
vessel pixels at threshold 0.2: 637 of 4800
```

The vessel centreline scores ~5× higher than the blob centre: the
blob's two similar eigenvalues push `Rb` towards 1 and suppress its
response, while the background stays at 0.

## API

- `hessian_eigenvalues(image, sigma)` → `(lambda1, lambda2)` float
  arrays, sorted so `|lambda1| <= |lambda2|`
- `frangi_vesselness(image, sigmas, beta=0.5, c=15.0)` → float array
  in [0, 1], same shape as the input
- `vessel_mask(vesselness, threshold)` → bool array, `True` where
  vesselness >= `threshold`

All functions validate their inputs and raise `ValueError` for
non-2D, empty, or non-finite images, `sigma <= 0`, empty `sigmas`,
`beta <= 0`, `c <= 0`, or a threshold outside [0, 1].

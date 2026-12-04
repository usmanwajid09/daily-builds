# Focus Stacking

Focus stacking from scratch (numpy only) — no OpenCV, no PIL, no scipy.

A focus stack is a set of photos of the same scene taken with different
focal planes: in each shot only one depth layer is sharp. This merges
them into a single all-in-focus image by measuring, at every pixel, how
sharp each shot is there and keeping the sharpest one.

## How it works

1. **Laplacian** — each image is convolved with the 3×3 Laplacian kernel
   `[[0, 1, 0], [1, -4, 1], [0, 1, 0]]` (replicate padding). The second
   derivative responds strongly to edges and fine detail, which blur
   washes out, so sharp regions have a large Laplacian and blurred or
   flat regions have almost none.
2. **Focus measure** — the local variance of the Laplacian over a
   `window` × `window` neighbourhood (default 5×5), computed with a
   summed-area table so the cost does not grow with the window size.
   A single noisy pixel cannot win; a whole sharp neighbourhood can.
3. **Per-pixel argmax** — at each pixel, the image with the highest
   focus measure contributes its pixel value. Ties go to the earliest
   image in the stack. The result is the all-in-focus composite plus a
   focus index map saying which image each pixel came from.

## Run

```bash
python focus_stacking/demo.py
python -m pytest tests/test_focus_stacking.py -q
```

## Example

Demo on a 60×80 synthetic scene (bright disc left, bright rectangle
right, fine checkerboard texture), stacked from 3 images — left sharp /
right blurred, the opposite, and fully blurred:

```
scene: 60x80 grayscale, stack of 3 images
focus index 0: 2180 pixels (45.4%)
focus index 1: 2620 pixels (54.6%)
focus index 2: 0 pixels (0.0%)
MAE stacked vs sharp scene: 0.016
MAE single blurred image vs sharp scene: 15.507
stacked is 991.3x closer to the sharp scene
```

The fully blurred image contributes nothing (0%), and the index map
splits cleanly down the middle — `0`s on the left, `1`s on the right
(the small patch of `1`s inside the disc is the disc interior, where
the sharp image is clipped flat at 255 so the blurred gradient scores
higher; those pixels are ~255 either way, hence the near-zero MAE).

## API

- `laplacian(image)` → float64 array, same shape as the input
- `focus_measure(image, window=5)` → float64 array of local Laplacian
  variance, same shape as the input
- `focus_measures(images, window=5)` → float64 array of shape
  `(N, H, W)`, the focus measure of each image in the stack
- `focus_stack(images, window=5)` → `(stacked_image, focus_index_map)`,
  the composite float64 image and an int index map of the same shape

Inputs must be at least 2 finite, non-empty 2D arrays of the same shape;
`window` must be an odd integer ≥ 1. Violations raise `ValueError`.

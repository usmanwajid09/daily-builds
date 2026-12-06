# face_landmarks_simple

Simple facial landmark detection on synthetic faces — numpy + stdlib
only (no scipy, cv2 or matplotlib).

## What it does

Given an HxWx3 RGB image, it finds a face and returns six landmarks:

- `left_eye`, `right_eye` — centroids of dark pixels in the upper
  third of the face, split into left/right halves
- `nose_tip` — centre of the face bounding box at ~55% height
- `mouth_left`, `mouth_right`, `mouth_center` — leftmost/rightmost
  dark pixels and centroid of dark pixels in the lower third

plus `face_bbox` as `(r0, c0, r1, c1)`.

## How it works

1. **Skin mask** (`detect_skin_mask`): a pixel counts as skin when
   R > 95, G > 40, B > 20, R > G > B and R − B > 15.
2. **Face box** (`find_face_bbox`): bounding box of the largest
   connected skin region, found with a flood-fill/BFS connected-
   components labelling.
3. **Landmarks** (`detect_landmarks`): dark pixels are those whose
   luminance is below 70% of the face mean, restricted to the face
   interior — the exterior (background corners inside the bbox
   rectangle) is flood-filled away from the bbox border, so only the
   eyes and mouth inside the face count as dark.
4. `make_synthetic_face(height=120, width=100, seed=0)` draws a known
   synthetic face (skin ellipse, dark eye ellipses, nose shading, dark
   mouth) and returns `(image, ground_truth)` so the demo and tests
   can measure error against known positions.

Invalid inputs (non-array, 2D array, wrong channel count, empty image,
non-uint8/non-float dtype) raise `ValueError` with a clear message;
an image with no skin region raises `ValueError("no face detected")`.

## How to run

```bash
python face_landmarks_simple/demo.py
python -m pytest tests/test_face_landmarks_simple.py -q
```

## Example output

```
Image size: 100x120 (WxH)
Face bbox (r0, c0, r1, c1): (20, 14, 101, 87)
Landmarks (row, col) and error vs ground truth (pixels):
  left_eye     detected=( 42.00,  35.00)  truth=( 42.00,  35.00)  error= 0.00 px
  right_eye    detected=( 42.00,  65.00)  truth=( 42.00,  65.00)  error= 0.00 px
  nose_tip     detected=( 64.55,  50.50)  truth=( 64.00,  50.00)  error= 0.74 px
  mouth_left   detected=( 80.00,  40.00)  truth=( 80.00,  40.00)  error= 0.00 px
  mouth_right  detected=( 80.00,  60.00)  truth=( 80.00,  60.00)  error= 0.00 px
  mouth_center detected=( 80.00,  50.00)  truth=( 80.00,  50.00)  error= 0.00 px
Mean landmark error: 0.12 px
```

(The nose tip is a geometric estimate — box centre at 55% height —
so its sub-pixel error comes from the integer bbox, not from a
detected feature.)

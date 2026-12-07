# Document Dewarping

Dewarp a synthetically curled document (numpy only) under a
column-wise vertical displacement model.

## How it works

A curling page displaces each column vertically by `d(x)`, varying
smoothly across the page. Warping samples
`warped[y, x] = flat[y - d(x), x]`; dewarping applies the inverse
mapping `dewarped[y, x] = warped[y + d(x), x]` with bilinear
(vertical) interpolation. Given the true profile, the flat page is
recovered up to interpolation blur and content pushed off the page.

- `displacement_profile(width, amplitude, kind)` — `sine` (zero at
  edges, max in middle) or `quadratic` (max at edges) profile.
- `warp_document(image, displacement, fill=255)` / 
  `dewarp_document(image, displacement, fill=255)` — grayscale or
  colour, uint8 preserved.
- `make_document(height, width)` — synthetic page: title bar and
  text-like word segments on white.
- `mean_absolute_error(a, b)` — per-pixel MAE.

Invalid inputs raise `ValueError`.

## How to run

```bash
python document_dewarping/demo.py
python -m pytest tests/test_document_dewarping.py -q
```

## Example output

```
Document shape: (160, 200), max curl displacement: 18.0 px
MAE vs flat original: curled 61.02 -> dewarped 6.64 (0-255)
```

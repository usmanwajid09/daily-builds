# Shadow Removal (Simple)

Shadow detection and removal on a synthetic scene (numpy only).

## How it works

A shadow scales illumination by alpha < 1 and adds blue skylight, so
shadowed pixels are dark relative to the scene's bright
(90th-percentile) luminance *and* have raised blue chromaticity
`B / (R + G + B)`. Combining both cues avoids flagging merely dark,
warm objects.

- `make_synthetic_scene(size, alpha, ambient)` — bright shapes, a
  diagonal shadow band; returns `(shadowed, shadow_mask, original)`.
- `detect_shadow(image, darkness_ratio=0.6, blue_chroma_min=0.20)` —
  boolean shadow mask from the two cues above.
- `remove_shadow(image, mask, scale=None)` — multiplies shadowed
  pixels by a per-channel illumination scale estimated from the
  median lit vs shadowed colour (also undoing the blue cast), or by
  an explicit scalar `scale`.
- `evaluate_shadow(...)` — detection IoU and MAE before/after.

Assumes a mostly bright scene and one shadow strength. Invalid
inputs raise `ValueError`.

## How to run

```bash
python shadow_removal_simple/demo.py
python -m pytest tests/test_shadow_removal_simple.py -q
```

## Example output

```
Scene shape: (128, 128, 3), shadow covers 48.8% of pixels
Detection IoU: 1.000
MAE vs original: 39.14 -> 5.46 (per channel, 0-255)
```

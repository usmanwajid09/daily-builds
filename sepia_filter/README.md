# Sepia Filter

Warm brown sepia tone for RGB images (numpy only).

Each output pixel is a fixed linear mix of the input channels,
`out = M @ [R, G, B]`, with the classic sepia matrix

```
[[0.393, 0.769, 0.189],
 [0.349, 0.686, 0.168],
 [0.272, 0.534, 0.131]]
```

The red row weights the input most and the blue row least, so neutral
grays come out warm (R > G > B), like an old photographic print. A
`strength` in [0, 1] blends between the original image and full sepia.

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1]. The
output mirrors the input kind.

## Run

```bash
python sepia_filter/demo.py
python -m pytest tests/test_sepia_filter.py -q
```

## Example

```python
from sepia_filter import apply_sepia, channel_means, make_test_image

image = make_test_image(64, 64)       # gradients + disc, float in [0, 1]
sepia = apply_sepia(image)            # full sepia
half = apply_sepia(image, strength=0.5)
print(channel_means(sepia))           # (R, G, B) means, R warmest
```

## API

- `apply_sepia(image, strength=1.0)` → sepia-toned image, same kind/shape
- `sepia_matrix()` → the 3x3 colour matrix (a copy)
- `channel_means(image)` → `(R, G, B)` mean tuple in [0, 1] units
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image

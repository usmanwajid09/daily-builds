# Pixelate Filter

Mosaic pixelation for RGB images (numpy only).

The image is divided into square blocks and every pixel in a block is
replaced with the block's mean colour. Detail smaller than the block
size is destroyed (the classic face/plate anonymisation effect) while
overall tones survive: the global mean colour is preserved exactly,
because each block keeps its own mean. Edge blocks are partial when
the block size does not divide the image dimensions.

Images are HxWx3 arrays: uint8 in [0, 255] or float in [0, 1]. The
output mirrors the input kind.

## Run

```bash
python pixelate_filter/demo.py
python -m pytest tests/test_pixelate_filter.py -q
```

## Example

```python
from pixelate_filter import apply_pixelate, count_unique_colors, make_test_image

image = make_test_image(64, 64)          # gradients + disc, float in [0, 1]
out = apply_pixelate(image, block_size=8)
print(count_unique_colors(image), "->", count_unique_colors(out))
print(image.mean(), out.mean())          # identical: mean is preserved
```

## API

- `apply_pixelate(image, block_size=8)` → mosaic image, same kind/shape
- `count_unique_colors(image)` → number of distinct RGB colours
- `make_test_image(height=64, width=64)` → deterministic synthetic RGB image

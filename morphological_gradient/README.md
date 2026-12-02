# Morphological Gradient

Edge detection with mathematical morphology (numpy only). The
morphological gradient is `dilation - erosion` with a structuring
element: zero in flat regions, large at edges. Three variants are
provided — `standard` (dilation − erosion), `internal` (image −
erosion, edges on the bright side) and `external` (dilation − image,
edges on the dark side) — plus a multi-scale gradient that takes the
maximum response over several structuring-element sizes. Works on
grayscale (2D) and RGB (3D) images.

## Run

```bash
python morphological_gradient/demo.py
python -m pytest tests/test_morphological_gradient.py -q
```

## Example

```python
from morphological_gradient import morphological_gradient, multiscale_morphological_gradient

grad = morphological_gradient(image, size=3, shape="square", mode="standard")
multi = multiscale_morphological_gradient(image, sizes=(3, 5, 7))
```

Demo on a synthetic 64×64 image (bright disc + rectangle):

```
 standard gradient: max= 200.0  edge pixels=296
 internal gradient: max= 200.0  edge pixels=138
 external gradient: max= 200.0  edge pixels=158
multiscale gradient: max= 200.0  edge pixels=880
Standard gradient (ASCII, # = edge):
................................
................................
......########..................
.....####...####................
....###.......##................
....##........##................
.....###.....###................
......#########.................
................................
...................###########..
...................###########..
...................##.......##..
...................##.......##..
...................###########..
................................
................................
```

## API

- `structuring_element(size=3, shape="square")` → boolean element; shapes `square`, `cross`, `disk`
- `dilate(image, size=3, shape="square")` → local maximum under the element
- `erode(image, size=3, shape="square")` → local minimum under the element
- `morphological_gradient(image, size=3, shape="square", mode="standard")` → gradient image
- `multiscale_morphological_gradient(image, sizes=(3, 5, 7), shape="square")` → max gradient over sizes
- `edge_pixel_count(gradient, threshold=None)` → pixels at/above threshold (default: mean + std)

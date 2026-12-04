# Morphological Reconstruction

Morphological reconstruction by dilation (and its dual, reconstruction
by erosion), implemented from scratch with numpy only — no OpenCV, no
scipy. Reconstruction grows a *marker* image inside a *mask* image,
one geodesic step at a time, until nothing changes. The result is the
part of the mask that is connected to the marker.

## How it works

**Geodesic dilation** is one step: dilate the marker with a 3x3
structuring element (4- or 8-connectivity), then take the pointwise
minimum with the mask (`dilated & mask`). The mask caps the growth, so
the marker can only spread inside the mask. **Reconstruction by
dilation** repeats that step until the image stops changing
(stability). The number of steps is bounded by the image size and is
typically the geodesic distance from the marker to the farthest
reached pixel.

**Reconstruction by erosion** is the dual: erode the marker, then take
the pointwise maximum with the mask (`eroded | mask`), iterated to
stability. Here the marker must be a *superset* of the mask. Duality:
`reconstruction_by_erosion(m, M) == ~reconstruction_by_dilation(~m, ~M)`.

**Hole filling** uses reconstruction on the complement: seed a marker
with the background pixels on the image border, reconstruct it under
the complement of the image, and whatever complement pixels are *not*
reached are holes — background regions enclosed by foreground, with no
path to the border. Filling them is just OR-ing them into the image.
A notch open to the border is background, not a hole, and stays open.

**Removing border objects** is the mirror image: seed a marker with
the foreground pixels on the border, reconstruct under the image
itself, and subtract the result — only objects touching the border go.

All operations are vectorised numpy shifts (no per-pixel Python
loops), and every function validates its input: 2D boolean (or 0/1)
arrays, matching shapes, non-empty, connectivity in (4, 8), marker a
subset of the mask for dilation (superset for erosion) — violations
raise `ValueError` with a clear message.

## API

```python
from morphological_reconstruction import (
    geodesic_dilation, geodesic_erosion,
    reconstruction_by_dilation, reconstruction_by_erosion,
    fill_holes, remove_border_objects,
)

result, n_iterations = reconstruction_by_dilation(marker, mask)
result, n_iterations = reconstruction_by_erosion(marker, mask)
filled = fill_holes(binary)
cleaned = remove_border_objects(binary)
```

`reconstruction_by_dilation` / `reconstruction_by_erosion` return
`(result, n_iterations)`; `n_iterations` is 0 when the marker is
already stable (e.g. `marker == mask`). Empty and all-ones images are
handled: reconstructing an empty marker under an empty mask returns
the empty image, and `fill_holes` on an image with no holes returns it
unchanged.

## Run

```bash
PYTHONDONTWRITEBYTECODE=1 python morphological_reconstruction/demo.py
python -m pytest tests/test_morphological_reconstruction.py -q
```

## Example output

```
image: 50x70 binary
hole size: 49 pixels
large-disc area before fill: 564 pixels
large-disc area after fill:  613 pixels (grew by 49, == hole size: True)
hole pixels remaining after fill: 0
fill-holes reconstruction iterations: 24
seed-in-disc reconstruction iterations: 19
border speck pixels before: 9, after remove_border_objects: 0
small disc kept: 149 of 149 pixels
```

The demo builds a 50x70 image — a large disc (radius 14) with a
49-pixel hole, a smaller disc (radius 7) without a hole, and a 3x3
speck touching the top-left border — then fills the hole (the disc
grows by exactly the hole size) and removes the border speck while
keeping both discs intact. An ASCII rendering of the before/after
images is printed as well.

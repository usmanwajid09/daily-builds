# Multi-Scale Template Matching

Finds a template inside a larger grayscale image with normalised
cross-correlation (NCC), allowing the template to appear at a
different scale (numpy only).

The search is coarse-to-fine: for each candidate scale the template
is resampled with bilinear interpolation, then matched through an
image pyramid — an exhaustive NCC search on the coarsest level,
refined level by level inside a small window around the projected
position. The best NCC score across all scales wins. NCC is 1.0 for
an exact match and is invariant to brightness offsets and contrast
scaling of the window.

## Run

```bash
python template_matching_multiscale/demo.py
python -m pytest tests/test_template_matching_multiscale.py -q
```

## Example

```python
from template_matching_multiscale import match_template_multiscale

result = match_template_multiscale(scene, template, scales=(0.5, 0.75, 1.0, 1.5, 2.0))
# {'x': 47, 'y': 63, 'scale': 0.5, 'score': 1.0, 'template_shape': (10, 10)}
```

Demo on a 100×120 noisy scene with a distinctive 20×20 template
(a bright disc with a dark bar) planted at (47, 63) rescaled to 0.5×.

## Example output

```
scene: 100x120, template: 20x20, planted at (47, 63) scaled 0.5x (10x10)
found: (47, 63) at scale 0.5x, NCC score 1.0000
location error: dx=0 px, dy=0 px, scale correct: True
The pyramid search finds the half-scale template exactly, with an NCC score of 1.000.
```

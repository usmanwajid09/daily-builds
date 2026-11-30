# Poisson Blending

Gradient-domain seamless cloning (Poisson blending) for grayscale
images (numpy only).

The blended patch keeps the *gradients* of the source patch while
matching the target image on the patch boundary, so the pasted region
sits seamlessly instead of leaving a visible step.  The Poisson
equation is solved directly over the masked pixels
(`numpy.linalg.solve`); the mask defaults to the whole patch.

## Run

```bash
python poisson_blending/demo.py
python -m pytest tests/test_poisson_blending.py -q
```

## Example

```python
from poisson_blending import poisson_blend, naive_paste, seam_error

blended = poisson_blend(target, source, top_left=(18, 28), mask=disc)
print(seam_error(blended, target, (18, 28), disc))
```

Demo on a 60×80 target with a smooth gradient background and a
24×24 source patch holding a smooth bright bump, blended over a
disc-shaped mask (377 px).

## Example output

```
target: 60x80, patch: 24x24 at (18, 28), mask = 377 px
naive paste seam error:   37.97
Poisson blend seam error: 1.59
seam reduced by 95.8%
Poisson blending keeps the source gradients while matching the target on the boundary, so the disc sits seamlessly.
```

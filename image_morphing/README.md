# Image Morphing

Morphs one image into another (numpy only) with the classic
two-step recipe:

1. **Warp** — corresponding control points on the two images
   (centre + an ordered ring of boundary points) define a fan
   triangulation. At morph parameter `t` the intermediate control
   points are `(1 - t) * points_a + t * points_b`; each source image
   is warped onto that intermediate geometry with an affine warp
   per triangle (inverse mapping, bilinear sampling). No Delaunay
   triangulation is needed for the fan layout.
2. **Cross-dissolve** — the two warped images are blended as
   `(1 - t) * warp_a + t * warp_b`.

## Run

```bash
python image_morphing/demo.py
python -m pytest tests/test_image_morphing.py -q
```

## Example

```python
from image_morphing import morph_images, morph_sequence

mid = morph_images(square, diamond, points_sq, points_di, 0.5)
frames = morph_sequence(square, diamond, points_sq, points_di, n_frames=5)
```

Demo morphs a white filled square into a white filled diamond
(a square rotated 45 degrees) (64×64, radius/half-side 18) at
t = 0, 0.5 and 1.

## Example output

```
t=0.0: white area 1369 px
t=0.5: white area 989 px
t=1.0: white area 685 px
MSE morph(0) vs square: 0.000000
MSE morph(1) vs diamond: 0.000000
square area: 1369 px, diamond area: 685 px, mid-morph area: 989 px
The endpoints reproduce the two shapes exactly; the halfway frame is an in-between shape with an area between the square and the diamond.
```

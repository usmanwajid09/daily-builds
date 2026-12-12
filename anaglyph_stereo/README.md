# anaglyph_stereo

Build a red-cyan anaglyph 3-D image from a left/right stereo pair: the left
view goes into the red channel, the right view into green+blue, and red/cyan
glasses fuse the two.

## Methods

| method | red channel | cyan channels | notes |
|---|---|---|---|
| `true` | left red | right green, blue | darkest, least ghosting |
| `gray` | left luminance | right luminance | monochrome, no rivalry |
| `half-color` | left red | right luminance | default; good compromise |
| `optimized` | Dubois projection | Dubois projection | least-squares matrices minimising ghosting for typical filters |

## Usage

```python
from anaglyph_stereo.anaglyph_stereo import make_anaglyph, shift_image
anaglyph = make_anaglyph(left, right, method="half-color", disparity=6)
```

- Inputs are `HxWx3`, either `uint8` (0–255) or float in `[0, 1]`; the
  output matches the input scale.
- `disparity` shifts the right view left by that many pixels to set the
  zero-parallax (screen) plane; vacated columns replicate the edge.
- `shift_image(img, dx)` is exposed for manual horizontal shifts.

Run `demo.py` to compare all four methods on a synthetic pair; tests live in
`tests/test_anaglyph_stereo.py`.

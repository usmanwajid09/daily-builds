# LBP Texture

Local Binary Patterns for texture description and classification
(numpy only).

## How it works

Each interior pixel's 8 neighbours are thresholded against the centre
value, giving an 8-bit code. Codes with at most two 0/1 transitions
are *uniform* patterns (58 of them); all others share one bin, so a
texture becomes a 59-bin histogram, compared between images with the
chi-square distance.

- `lbp_codes(image)` — codes for interior pixels, shape `(H-2, W-2)`.
- `lbp_histogram(image, normalize=True)` — 59-bin histogram.
- `chi_square_distance(hist_a, hist_b)` — `sum (a-b)^2 / (a+b)`.
- `classify_texture(query, references, labels)` — nearest reference
  label by chi-square distance.
- `make_texture(kind, size, seed, noise)` — synthetic `stripes_h`,
  `stripes_v`, `checker`, `dots` or `noise` texture.

Invalid inputs raise `ValueError`.

## How to run

```bash
python lbp_texture/demo.py
python -m pytest tests/test_lbp_texture.py -q
```

## Example output

```
Texture classes: ['stripes_h', 'stripes_v', 'checker', 'dots', 'noise']
Classification accuracy: 15/15 = 100.0%
```

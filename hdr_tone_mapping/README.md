# hdr_tone_mapping

Numpy HDR tone mapping: linear float radiance (values from ~0 to
thousands) in, displayable `[0, 1]` LDR out. Operators act on
Rec. 709 luminance and scale colour channels by the same ratio, so
hue is preserved.

## API

- `tone_map(image, method="reinhard", exposure=1.0, gamma=1.0, white_point=None, radius=8)`
  — dispatcher; gamma is applied after mapping.
- `reinhard(image, exposure=1.0, white_point=None)` — global
  `L/(1+L)`; with `white_point`, the extended form maps that
  (exposed) luminance exactly to 1.
- `exponential(image, exposure=1.0)` — `1 - exp(-exposure * L)`.
- `local_reinhard(image, exposure=1.0, radius=8, detail_strength=1.0)`
  — base/detail split: box-blurred luminance is Reinhard-compressed
  and the local detail ratio multiplied back, so a bright window
  does not flatten the room. Uniform images match global Reinhard.
- `gamma_correct(image, gamma=2.2)`, `luminance(image)`,
  `log_average_luminance(image)`.

Input is `H x W` or `H x W x C` (C = 1 or 3), non-negative and
finite; output is a new array of the same shape in `[0, 1]`.
Negative/non-finite values, bad shapes, unknown methods and
non-positive exposure/gamma raise `ValueError`.

## Demo

```bash
python hdr_tone_mapping/demo.py
```

## Tests

```bash
python -m pytest tests/test_hdr_tone_mapping.py -q
```

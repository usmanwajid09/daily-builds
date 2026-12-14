# Shock Filter

Osher-Rudin shock filtering: sharpen blurred edges back into steps.
Images are float arrays in `[0, 1]`, grayscale `(H, W)` or RGB
`(H, W, 3)` (channels filtered independently).

## How it works

The image evolves by the PDE `u_t = -sign(Laplacian(u)) * |grad(u)|`,
integrated with explicit Euler steps of size `dt`. Pixels on the
bright side of a blurred edge are pushed brighter and pixels on the
dark side darker, so a soft ramp collapses towards a sharp step,
while flat regions (zero gradient) do not move. The Laplacian and
gradient are measured on a Gaussian-smoothed copy (`sigma`) each
iteration so noise does not create spurious shocks. Too many
iterations overshoot, so keep `iterations * dt` modest (~1).

## Usage

```python
import numpy as np
from shock_filter.shock_filter import gaussian_blur, shock_filter

image = np.full((30, 60), 0.2)
image[:, 30:] = 0.8
blurred = gaussian_blur(image, sigma=2.0)
sharpened = shock_filter(blurred, iterations=10, dt=0.1, sigma=1.0)
```

Helpers: `shock_step`, `gaussian_blur`, `laplacian`,
`gradient_magnitude`, `max_edge_gradient`.

## Run

```bash
python shock_filter/demo.py
python -m pytest tests/test_shock_filter.py -q
```

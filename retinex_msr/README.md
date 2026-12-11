# Multi-Scale Retinex with Colour Restoration (MSRCR), from scratch

Illumination correction with numpy only. Single-scale Retinex subtracts
a Gaussian-blurred copy in the log domain (`log I - log blur(I)`),
estimating reflectance. Multi-scale Retinex averages several blur
scales to balance local contrast against colour fidelity, and MSRCR
multiplies by a colour-restoration factor
`beta * (log(alpha * I_i) - log(sum_j I_j))` to restore the saturation
MSR loses, then normalises to 0-255 (Jobson, Rahman & Woodell).

## Why

Photos with deep shadow on one side and glare on the other defeat
global contrast stretching. Retinex removes the slowly varying
illumination while keeping reflectance detail, so shaded regions become
readable without blowing out bright ones — useful for surveillance,
document scans, and underwater/low-light enhancement.

Input is HxW or HxWx3 non-negative float; MSRCR needs HxWx3. Default
sigmas (15, 80, 250) suit large photos — pass smaller ones for small
images.

## Usage

```bash
python retinex_msr/demo.py
```

```python
import numpy as np
from retinex_msr.retinex_msr import msrcr

image = np.random.default_rng(0).uniform(0, 255, (96, 96, 3))
enhanced = msrcr(image, sigmas=(3.0, 10.0, 30.0))  # 0-255
```

## Run tests

```bash
python -m pytest tests/test_retinex_msr.py -v
```

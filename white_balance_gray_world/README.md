# White Balance: Gray World + White Patch, from scratch

Colour-cast correction with numpy only. **Gray world** assumes the
average scene colour is gray and scales channels until their means
match; **white patch** assumes the brightest pixels (99th percentile by
default, so a few hot pixels cannot dominate) are white and equalises
those instead. Both reduce to one gain per channel.

## Why

Under tungsten light photos come out orange, under shade blue. Dividing
out the estimated illuminant is the first step of every camera pipeline
and a cheap fix for product photos, scanned documents, and datasets
collected under mixed lighting. Gray world fails when one colour
dominates the scene (a forest, a red wall); white patch fails when
nothing in frame is actually white.

Input is an HxWx3 non-negative float image (any scale, e.g. 0-255).

## Usage

```bash
python white_balance_gray_world/demo.py
```

```python
import numpy as np
from white_balance_gray_world.white_balance_gray_world import white_balance

image = np.random.default_rng(0).uniform(0, 255, (64, 64, 3)) * [1.4, 1.0, 0.6]
balanced, gains = white_balance(image, method="gray_world")
print(gains)
```

## Run tests

```bash
python -m pytest tests/test_white_balance_gray_world.py -v
```

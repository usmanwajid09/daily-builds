# Single-Scale Retinex (SSR)

Illumination correction from scratch (numpy only): `gain * (log(I+1) - log(G*I+1)) + offset`, clipped to [0,255], where `G` is a wide Gaussian surround (`sigma`). Removes slow lighting gradients/shadows while keeping local detail. RGB is processed per channel.

```python
from retinex_ssr import retinex_ssr
corrected = retinex_ssr(image, sigma=15.0, gain=80.0, offset=128.0)
```

Invalid images/parameters raise `ValueError`.

Demo: `python retinex_ssr/demo.py` · Tests: `python -m pytest tests/test_retinex_ssr.py -q`

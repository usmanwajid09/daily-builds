# Homomorphic Filter

Illumination correction in the FFT log domain (numpy only). `log1p` turns illumination x reflectance into a sum; the filter `H = (gamma_h-gamma_l)(1-exp(-c*D^2/D0^2)) + gamma_l` attenuates low frequencies (`gamma_l<1`) and boosts detail (`gamma_h>1`), then `expm1` and clip to [0,255]. RGB is filtered per channel.

```python
from homomorphic_filter import homomorphic_filter
corrected = homomorphic_filter(image, gamma_l=0.5, gamma_h=2.0, cutoff=30.0)
```

Invalid images/parameters raise `ValueError`.

Demo: `python homomorphic_filter/demo.py` · Tests: `python -m pytest tests/test_homomorphic_filter.py -q`

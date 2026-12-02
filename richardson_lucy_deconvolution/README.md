# Richardson-Lucy Deconvolution

Iterative image deconvolution with a known point spread function
(PSF), by the Richardson-Lucy algorithm (numpy only). The estimate is
updated multiplicatively:

```
estimate <- estimate * conv(blurred / conv(estimate, PSF), PSF*)
```

where `PSF*` is the flipped PSF. All convolutions use the FFT, so
large PSFs stay fast, and the estimate is kept non-negative, which is
the natural constraint for images. Gaussian and straight-line motion
PSFs are provided. More iterations sharpen further but eventually
amplify noise, so stop once the PSNR stops improving (about 20–50
iterations for a noise-free blur). Works on grayscale (2D) and RGB
(3D) images.

## Run

```bash
python richardson_lucy_deconvolution/demo.py
python -m pytest tests/test_richardson_lucy_deconvolution.py -q
```

## Example

```python
from richardson_lucy_deconvolution import make_gaussian_psf, richardson_lucy

psf = make_gaussian_psf(size=15, sigma=2.0)
restored = richardson_lucy(blurred, psf, iterations=30)
```

Demo on a synthetic 64×64 image (bright disc + rectangle), blurred
with a Gaussian PSF (15×15, sigma 2.0):

```
Image size: 64x64, Gaussian PSF 15x15 sigma=2.0
PSNR blurred vs sharp: 20.94 dB
PSNR after  5 RL iterations: 22.60 dB
PSNR after 15 RL iterations: 23.40 dB
PSNR after 30 RL iterations: 23.94 dB
Restored range: [0.0, 239.9] (sharp max 200.0)
```

## API

- `make_gaussian_psf(size=15, sigma=2.0)` → centred, normalised Gaussian PSF
- `make_motion_psf(length=15, angle_degrees=0.0)` → straight-line motion-blur PSF
- `apply_blur(image, psf)` → blurred image (FFT convolution)
- `richardson_lucy(blurred, psf, iterations=20)` → restored image (non-negative)
- `psnr(reference, other, max_value=255.0)` → dB (inf for identical images)

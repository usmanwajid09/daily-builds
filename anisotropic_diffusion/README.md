# Anisotropic Diffusion

Perona-Malik anisotropic diffusion denoising (numpy only). The image
is smoothed by an explicit diffusion step in which each neighbour
contributes in proportion to an edge-stopping function `g`: near 1 in
flat regions (diffuse freely) and near 0 across strong edges (stop).
Two edge-stopping functions are supported — `exponential`
(`exp(-(grad/K)^2)`) and `quadratic` (`1/(1+(grad/K)^2)`), where `K`
(conductance) is the gradient magnitude treated as an edge. The
explicit 4-neighbour scheme is stable for `delta_t <= 0.25`, which is
enforced. Works on grayscale (2D) and RGB (3D) images.

## Run

```bash
python anisotropic_diffusion/demo.py
python -m pytest tests/test_anisotropic_diffusion.py -q
```

## Example

```python
from anisotropic_diffusion import anisotropic_diffusion

denoised = anisotropic_diffusion(noisy, iterations=30, conductance=30.0,
                                 delta_t=0.15, mode="exponential")
```

Demo on a synthetic 64×64 image (bright disc + rectangle) with
Gaussian noise (sigma 15, fixed seed):

```
Image size: 64x64, noise sigma=15.0
PSNR noisy vs clean:    27.17 dB
PSNR denoised vs clean: 33.30 dB
Flat-region std noisy:    7.65
Flat-region std denoised: 0.80
Mean edge gradient noisy:    126.60
Mean edge gradient denoised: 120.96
```

The flat-region noise drops ~10× while the edge gradient is almost
fully preserved (120.96 vs 126.60) — that is the point of the
edge-stopping function.

## API

- `anisotropic_diffusion(image, iterations=20, conductance=30.0, delta_t=0.15, mode="exponential")` → denoised image
- `edge_stopping_function(gradient, conductance, mode="exponential")` → weights in (0, 1]
- `psnr(reference, other, max_value=255.0)` → dB (inf for identical images)

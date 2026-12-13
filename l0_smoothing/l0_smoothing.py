"""L0 gradient-minimization smoothing (Xu et al., SIGGRAPH Asia 2011).

Minimises ``sum (S - I)^2 + lambda * #{nonzero gradients of S}`` by
alternating minimisation: auxiliary gradient fields are hard-thresholded
(small gradients set exactly to zero) and the image sub-problem is solved
exactly in the Fourier domain with ``numpy.fft``.  The result is
piecewise-constant with sharpened major edges.  Best on small images
(FFT cost grows with size; tests/demo stay <= 64x64).

Images are 2-D grayscale float arrays in ``[0, 1]`` (``lambda_`` tuned
for that scale) or ``[0, 255]`` with ``lambda_`` scaled by 255**2.
"""
import numpy as np


def _validate(image, lambda_, kappa, beta_max):
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if not np.isfinite(lambda_) or lambda_ <= 0:
        raise ValueError(f"lambda_ must be positive, got {lambda_}")
    if not np.isfinite(kappa) or kappa <= 1:
        raise ValueError(f"kappa must be > 1, got {kappa}")
    if not np.isfinite(beta_max) or beta_max <= 0:
        raise ValueError(f"beta_max must be positive, got {beta_max}")
    return arr


def l0_smoothing(image, lambda_=0.02, kappa=2.0, beta_max=1e5):
    """Smooth ``image`` by L0 gradient minimisation.

    Parameters
    ----------
    image : (H, W) array_like
        Grayscale image, float in ``[0, 1]`` (or ``[0, 255]`` with
        ``lambda_`` scaled accordingly).
    lambda_ : float
        Smoothing strength; larger removes more gradients/texture.
        Typical range for ``[0, 1]`` images: 0.001--0.1.
    kappa : float
        Rate at which the penalty weight beta grows each iteration.
    beta_max : float
        Stopping value for beta.

    Returns
    -------
    numpy.ndarray
        Smoothed float64 image, same shape/scale as the input.
    """
    img = _validate(image, lambda_, kappa, beta_max)
    h, w = img.shape
    # Fourier symbols of the forward differences S[j+1] - S[j]:
    # DFT gives a factor exp(+2*pi*i*k/n) - 1 along each axis.
    kx = np.fft.fftfreq(w) * w
    ky = np.fft.fftfreq(h) * h
    fft_fx = np.exp(2j * np.pi * kx / w) - 1.0
    fft_fx = np.broadcast_to(fft_fx, (h, w))
    fft_fy = np.exp(2j * np.pi * ky / h) - 1.0
    fft_fy = np.broadcast_to(fft_fy[:, None], (h, w))
    denom_base = np.abs(fft_fx) ** 2 + np.abs(fft_fy) ** 2
    fft_img = np.fft.fft2(img)

    out = img.copy()
    beta = 2.0 * lambda_
    while beta < beta_max:
        # Gradients of current estimate (wrap-around differences).
        grad_x = np.roll(out, -1, axis=1) - out
        grad_y = np.roll(out, -1, axis=0) - out
        # Hard threshold: kill gradients too small to be worth keeping.
        keep = (grad_x ** 2 + grad_y ** 2) > lambda_ / beta
        aux_x = np.where(keep, grad_x, 0.0)
        aux_y = np.where(keep, grad_y, 0.0)
        # Solve image sub-problem in the Fourier domain.
        rhs = fft_img + beta * (
            np.conj(fft_fx) * np.fft.fft2(aux_x)
            + np.conj(fft_fy) * np.fft.fft2(aux_y))
        out = np.real(np.fft.ifft2(rhs / (1.0 + beta * denom_base)))
        beta *= kappa
    return out

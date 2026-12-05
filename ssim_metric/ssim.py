"""SSIM image similarity metric from scratch (numpy only).

Implements the Structural Similarity Index Measure (Wang et al., 2004)
using local Gaussian-weighted windows, plus PSNR and multi-scale SSIM
(MS-SSIM). No OpenCV, no scipy, no matplotlib -- just numpy.
"""

import numpy as np

__all__ = [
    "gaussian_kernel_1d",
    "ssim_map",
    "ssim",
    "psnr",
    "multiscale_ssim",
    "compare_images",
]

# Standard MS-SSIM weights (Wang et al., 2003), for up to 5 scales.
_MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def gaussian_kernel_1d(size=11, sigma=1.5):
    """Return a 1D Gaussian kernel of length ``size``, normalised to sum 1.

    Parameters
    ----------
    size : int, odd and positive (default 11).
    sigma : float, standard deviation, must be > 0 (default 1.5).
    """
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError(f"size must be a positive odd integer, got {size!r}")
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma!r}")
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def _pad_reflect(image, pad, axis):
    """Reflect-pad a 2D array along ``axis``; falls back to edge padding
    for tiny images."""
    if pad == 0:
        return image
    mode = "reflect" if pad < image.shape[axis] else "edge"
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (pad, pad)
    return np.pad(image, pad_width, mode=mode)


def _convolve_1d(image, kernel, axis):
    """Convolve a 2D array with a 1D kernel along ``axis`` (0 or 1).

    Uses reflection padding at the borders and a loop over kernel taps,
    which stays fully vectorised over the image itself.
    """
    pad = len(kernel) // 2
    padded = _pad_reflect(image, pad, axis)
    out = np.zeros_like(image, dtype=np.float64)
    if axis == 1:
        for i, w in enumerate(kernel):
            out += w * padded[:, i:i + image.shape[1]]
    else:
        for i, w in enumerate(kernel):
            out += w * padded[i:i + image.shape[0], :]
    return out


def _separable_filter(image, kernel):
    """Apply a separable 2D filter (rows then columns) with 1D ``kernel``."""
    return _convolve_1d(_convolve_1d(image, kernel, axis=1), kernel, axis=0)


def _validate_pair(img1, img2, data_range=255.0):
    """Validate a pair of images; return them as float64 2D arrays."""
    a = np.asarray(img1, dtype=np.float64)
    b = np.asarray(img2, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"images must be 2D grayscale arrays, got shapes {a.shape} and {b.shape}"
        )
    if a.shape != b.shape:
        raise ValueError(
            f"images must have the same shape, got {a.shape} and {b.shape}"
        )
    if a.size == 0:
        raise ValueError("images must be non-empty")
    if data_range <= 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    return a, b


def _ssim_components(img1, img2, window_size=11, k1=0.01, k2=0.03,
                    data_range=255.0):
    """Return (luminance_map, contrast_structure_map, ssim_map).

    Luminance compares local means, contrast/structure compares local
    variances and covariance -- the three terms of the SSIM formula.
    """
    kernel = gaussian_kernel_1d(window_size, sigma=1.5)
    mu1 = _separable_filter(img1, kernel)
    mu2 = _separable_filter(img2, kernel)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _separable_filter(img1 ** 2, kernel) - mu1_sq
    sigma2_sq = _separable_filter(img2 ** 2, kernel) - mu2_sq
    sigma12 = _separable_filter(img1 * img2, kernel) - mu1_mu2

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    luminance = (2.0 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)
    cs = (2.0 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    return luminance, cs, luminance * cs


def ssim_map(img1, img2, window_size=11, k1=0.01, k2=0.03, data_range=255.0):
    """Return the full SSIM map (same shape as the inputs).

    Each pixel holds the SSIM of the Gaussian-weighted window centred on
    it, combining luminance, contrast and structure terms.
    """
    a, b = _validate_pair(img1, img2, data_range)
    if not isinstance(window_size, (int, np.integer)) or window_size < 1 \
            or window_size % 2 == 0:
        raise ValueError(
            f"window_size must be a positive odd integer, got {window_size!r}")
    _, _, ssim_map_ = _ssim_components(a, b, window_size, k1, k2, data_range)
    return ssim_map_


def ssim(img1, img2, window_size=11, k1=0.01, k2=0.03, data_range=255.0):
    """Mean SSIM over the whole image; a float in [-1, 1].

    1.0 means the images are identical, 0 means no structural similarity.
    """
    return float(np.clip(
        ssim_map(img1, img2, window_size, k1, k2, data_range).mean(),
        -1.0, 1.0))


def psnr(img1, img2, data_range=255.0):
    """Peak signal-to-noise ratio in dB.

    Returns ``float('inf')`` for identical images (zero mean squared
    error). Higher is better; typical noisy images land around 20-35 dB.
    """
    a, b = _validate_pair(img1, img2, data_range)
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


def _downsample_by_2(image):
    """Downsample by a factor of 2 with simple 2x2 block averaging."""
    h, w = image.shape
    h2, w2 = h // 2, w // 2
    cropped = image[:2 * h2, :2 * w2]
    return cropped.reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def multiscale_ssim(img1, img2, levels=3, window_size=11, k1=0.01, k2=0.03,
                    data_range=255.0):
    """Multi-scale SSIM (MS-SSIM) as a single float in [-1, 1].

    The images are repeatedly downsampled by 2 (2x2 averaging). At each
    scale the contrast/structure term is kept; only the coarsest scale
    contributes its luminance term. Scales are combined with the
    standard weights (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
    truncated to ``levels``.
    """
    if not isinstance(levels, (int, np.integer)) or levels < 1 \
            or levels > len(_MS_SSIM_WEIGHTS):
        raise ValueError(
            f"levels must be an integer in 1..{len(_MS_SSIM_WEIGHTS)}, "
            f"got {levels!r}")
    a, b = _validate_pair(img1, img2, data_range)
    weights = _MS_SSIM_WEIGHTS[:levels]
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    msssim = 1.0
    for level in range(levels):
        luminance, cs, _ = _ssim_components(
            a, b, window_size, k1, k2, data_range)
        cs_mean = float(np.clip(cs.mean(), 0.0, 1.0))
        if level == levels - 1:
            l_mean = float(np.clip(luminance.mean(), 0.0, 1.0))
            msssim *= (cs_mean ** weights[level]) * (l_mean ** weights[level])
        else:
            msssim *= cs_mean ** weights[level]
        if level < levels - 1:
            if min(a.shape) < 4:
                raise ValueError(
                    "image too small to downsample for "
                    f"{levels} MS-SSIM levels (shape {a.shape})")
            a = _downsample_by_2(a)
            b = _downsample_by_2(b)
    return float(np.clip(msssim, -1.0, 1.0))


def compare_images(img1, img2, levels=3, window_size=11, k1=0.01, k2=0.03,
                   data_range=255.0):
    """Compare two images and return a dict with ``'ssim'``, ``'psnr'`` and
    ``'msssim'`` keys."""
    return {
        "ssim": ssim(img1, img2, window_size, k1, k2, data_range),
        "psnr": psnr(img1, img2, data_range),
        "msssim": multiscale_ssim(img1, img2, levels, window_size, k1, k2,
                                  data_range),
    }

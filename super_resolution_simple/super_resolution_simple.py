"""Single-image super-resolution from scratch (numpy + stdlib only).

Upsamples a low-resolution image by an integer factor using bilinear
interpolation, then refines it with iterative back-projection: the
upsampled image is downsampled back to the original size (area average),
the error against the original is upsampled and added back, and the
cycle repeats. A light unsharp-mask sharpen finishes the job.

Works on 2D grayscale (HxW) or 3D colour (HxWxC) images, float or uint8.
All public functions return float64 arrays.
"""

import numpy as np

__all__ = ["upsample_bilinear", "sharpen", "super_resolve", "psnr"]


def _validate_image(image):
    """Return the image as a float64 array, or raise ValueError."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"image must be 2D (HxW) or 3D (HxWxC), got {arr.ndim}D"
        )
    if arr.size == 0:
        raise ValueError("image must be non-empty")
    if arr.dtype.kind == "c":
        raise ValueError("complex images are not supported")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _validate_scale(scale):
    if isinstance(scale, bool) or not isinstance(scale, (int, np.integer)):
        raise ValueError(f"scale must be an integer >= 2, got {scale!r}")
    if int(scale) < 2:
        raise ValueError(f"scale must be an integer >= 2, got {scale}")
    return int(scale)


def upsample_bilinear(image, scale):
    """Bilinear-upsample a 2D or 3D image by integer ``scale`` >= 2.

    Each output pixel samples the input at ``(i + 0.5) / scale - 0.5``
    and blends its four nearest neighbours. Edge pixels are clamped,
    so no padding artefacts appear at the borders.
    """
    arr = _validate_image(image)
    scale = _validate_scale(scale)
    h, w = arr.shape[0], arr.shape[1]
    out_h, out_w = h * scale, w * scale

    src_y = (np.arange(out_h) + 0.5) / scale - 0.5
    src_x = (np.arange(out_w) + 0.5) / scale - 0.5
    y0 = np.clip(np.floor(src_y).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(src_x).astype(int), 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(src_y - np.floor(src_y), 0.0, 1.0)[:, None]
    wx = np.clip(src_x - np.floor(src_x), 0.0, 1.0)[None, :]

    # Build the four neighbour planes explicitly so the same code
    # works for 2D and 3D inputs.
    if arr.ndim == 2:
        top_left = arr[y0[:, None], x0[None, :]]
        top_right = arr[y0[:, None], x1[None, :]]
        bot_left = arr[y1[:, None], x0[None, :]]
        bot_right = arr[y1[:, None], x1[None, :]]
    else:
        top_left = arr[np.ix_(y0, x0)]
        top_right = arr[np.ix_(y0, x1)]
        bot_left = arr[np.ix_(y1, x0)]
        bot_right = arr[np.ix_(y1, x1)]
    if arr.ndim == 3:
        wy = wy[:, :, None]
        wx = wx[:, :, None]
    top = top_left * (1.0 - wx) + top_right * wx
    bottom = bot_left * (1.0 - wx) + bot_right * wx
    return top * (1.0 - wy) + bottom * wy


def _box_blur(image):
    """3x3 box blur via two separable 1D passes (edge-replicated)."""
    arr = _validate_image(image)
    kernel = np.array([1.0, 1.0, 1.0]) / 3.0

    def blur_axis(a, axis):
        padded = np.pad(a, [(1, 1) if i == axis else (0, 0)
                            for i in range(a.ndim)], mode="edge")
        out = np.zeros_like(a)
        for k in range(3):
            sl = [slice(None)] * a.ndim
            sl[axis] = slice(k, k + a.shape[axis])
            out += kernel[k] * padded[tuple(sl)]
        return out

    return blur_axis(blur_axis(arr, 0), 1)


def sharpen(image, amount=0.5):
    """Unsharp-mask sharpening: ``image + amount * (image - blur)``.

    ``amount`` must be a finite number >= 0; 0 leaves the image
    unchanged, ~0.5 is a clearly visible sharpen.
    """
    arr = _validate_image(image)
    if isinstance(amount, bool) or not isinstance(
        amount, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"amount must be a number >= 0, got {amount!r}")
    amount = float(amount)
    if not np.isfinite(amount) or amount < 0:
        raise ValueError(f"amount must be a finite number >= 0, got {amount}")
    if amount == 0:
        return arr.copy()
    return arr + amount * (arr - _box_blur(arr))


def _downsample_area(image, scale):
    """Downsample by ``scale`` with 2x2-style area averaging."""
    arr = _validate_image(image)
    scale = _validate_scale(scale)
    h, w = arr.shape[0], arr.shape[1]
    if h % scale or w % scale:
        raise ValueError(
            f"image size {(h, w)} is not divisible by scale {scale}"
        )
    if arr.ndim == 2:
        return arr.reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3))
    return arr.reshape(h // scale, scale, w // scale, scale, -1).mean(axis=(1, 3))


def super_resolve(image, scale=2, iterations=2):
    """Super-resolve an image by integer ``scale`` >= 2.

    Bilinear upsampling, then ``iterations`` rounds of back-projection
    (downsample the result, compare with the original, add the
    upsampled error back), finished with a light sharpen. The output
    is clipped to the input's value range so sharpening cannot create
    out-of-range overshoot.
    """
    arr = _validate_image(image)
    scale = _validate_scale(scale)
    if isinstance(iterations, bool) or not isinstance(
        iterations, (int, np.integer)
    ):
        raise ValueError(
            f"iterations must be an integer >= 1, got {iterations!r}"
        )
    iterations = int(iterations)
    if iterations < 1:
        raise ValueError(
            f"iterations must be an integer >= 1, got {iterations}"
        )

    up = upsample_bilinear(arr, scale)
    for _ in range(iterations):
        down = _downsample_area(up, scale)
        error = arr - down
        up = up + upsample_bilinear(error, scale)
    up = sharpen(up, amount=0.2)
    return np.clip(up, arr.min(), arr.max())


def psnr(a, b):
    """Peak signal-to-noise ratio in dB between two same-shape arrays.

    Returns ``inf`` for identical arrays. The peak signal is the
    largest value present in either array (255 for 8-bit style data),
    so ``psnr(zeros, 255 * ones)`` is 0 dB.
    """
    x = np.asarray(a)
    y = np.asarray(b)
    if x.shape != y.shape:
        raise ValueError(f"arrays must have the same shape, got {x.shape} and {y.shape}")
    if x.size == 0:
        raise ValueError("arrays must be non-empty")
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("arrays must contain only finite values")
    mse = float(np.mean((x - y) ** 2))
    if mse == 0.0:
        return float("inf")
    peak = float(max(x.max(), y.max()))
    if peak <= 0:
        raise ValueError("peak signal must be positive for non-identical arrays")
    return 10.0 * np.log10(peak ** 2 / mse)

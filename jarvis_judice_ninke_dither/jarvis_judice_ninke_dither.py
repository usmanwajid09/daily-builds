"""Jarvis-Judice-Ninke error-diffusion dithering (numpy only).

JJN spreads each pixel's quantisation error over twelve neighbours in
the next two rows with weights summing to the divisor 48, so all of
the error is diffused.  The wide kernel gives smoother gradients and
less grain than Floyd-Steinberg, at the cost of more computation and
slightly softer edges.  Images are float arrays in [0, 1]; output is
binary {0, 1}.
"""
import numpy as np


def _validate_image(image):
    """Return ``image`` as float64, raising ValueError on bad input.

    Images are 2D grayscale arrays with finite values in [0, 1]
    (0 = black, 1 = white).
    """
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D grayscale image, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"image dtype {arr.dtype} is not numeric")
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image contains non-finite values (NaN or inf)")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"image values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]"
        )
    return arr


def make_test_image(height=64, width=64):
    """Deterministic synthetic image: horizontal gradient + dark circle.

    The gradient sweeps black (left) to white (right); a circle in the
    centre is darkened, giving both smooth tones and a sharp edge.
    """
    for name, value in (("height", height), ("width", width)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) \
                or value < 8:
            raise ValueError(f"{name} must be an integer >= 8, got {value!r}")
    gradient = np.tile(np.linspace(0.0, 1.0, width), (height, 1))
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    radius = min(height, width) / 4.0
    circle = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
    image = gradient.copy()
    image[circle] = np.minimum(image[circle], 0.25)
    return image


def plain_threshold(image, threshold=0.5):
    """Baseline: binarise at a single global threshold -> {0, 1} uint8."""
    image = _validate_image(image)
    if not np.isscalar(threshold) or not np.isfinite(threshold) \
            or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must lie in [0, 1], got {threshold!r}")
    return (image >= threshold).astype(np.uint8)


def mse(original, binary):
    """Mean squared error between a grayscale image and a binary one."""
    original = _validate_image(original)
    binary = _validate_image(binary)
    if original.shape != binary.shape:
        raise ValueError(
            f"shape mismatch: {original.shape} vs {binary.shape}")
    return float(np.mean((original - binary) ** 2))


def block_mean_mse(original, binary, block=8):
    """MSE between 8x8 block means -- how well local tone is preserved.

    Per-pixel MSE always favours plain thresholding (it picks the
    nearest binary value at every pixel).  Block-mean MSE measures
    what dithering is actually for: the average tone of a small
    neighbourhood, as the eye perceives it from a distance.
    """
    original = _validate_image(original)
    binary = _validate_image(binary)
    if original.shape != binary.shape:
        raise ValueError(
            f"shape mismatch: {original.shape} vs {binary.shape}")
    if not isinstance(block, (int, np.integer)) or isinstance(block, bool) \
            or block < 1:
        raise ValueError(f"block must be a positive integer, got {block!r}")
    h = (original.shape[0] // block) * block
    w = (original.shape[1] // block) * block
    if h == 0 or w == 0:
        raise ValueError(f"block={block} larger than image {original.shape}")

    def block_means(a):
        return a[:h, :w].reshape(h // block, block, w // block, block) \
            .mean(axis=(1, 3))

    return float(np.mean((block_means(original) - block_means(binary)) ** 2))


def _compare(image, output):
    """Stats dict comparing a dithered output with plain thresholding."""
    baseline = plain_threshold(image)
    return {
        "input_mean": float(image.mean()),
        "output_mean": float(output.mean()),
        "output_mse": mse(image, output),
        "output_block_mse": block_mean_mse(image, output),
        "threshold_mean": float(baseline.mean()),
        "threshold_mse": mse(image, baseline),
        "threshold_block_mse": block_mean_mse(image, baseline),
    }


# Raw (dy, dx, weight) taps; each is divided by DIVISOR when applied.
KERNEL = ((0, 1, 7), (0, 2, 5), (1, -2, 3), (1, -1, 5), (1, 0, 7), (1, 1, 5), (1, 2, 3), (2, -2, 1), (2, -1, 3), (2, 0, 5), (2, 1, 3), (2, 2, 1))
DIVISOR = 48


def kernel_weights():
    """Normalised (dy, dx, weight) taps actually applied to the error."""
    return tuple((dy, dx, weight / DIVISOR) for dy, dx, weight in KERNEL)


def _diffuse(image, serpentine=False):
    work = image.copy()
    out = np.zeros(image.shape, dtype=np.uint8)
    height, width = image.shape
    for y in range(height):
        reverse = serpentine and y % 2 == 1
        xs = range(width - 1, -1, -1) if reverse else range(width)
        direction = -1 if reverse else 1
        for x in xs:
            old = work[y, x]
            new = 1.0 if old >= 0.5 else 0.0
            out[y, x] = int(new)
            error = old - new
            for dy, dx, weight in KERNEL:
                ny, nx = y + dy, x + dx * direction
                if 0 <= ny < height and 0 <= nx < width:
                    work[ny, nx] += error * weight / DIVISOR
    return out


def jarvis_judice_ninke_dither(image, serpentine=False):
    """Dither ``image`` by error diffusion -> binary {0, 1} uint8.

    With ``serpentine=True`` alternate rows are scanned right-to-left
    (kernel mirrored), which reduces directional artefacts.
    """
    image = _validate_image(image)
    if not isinstance(serpentine, bool):
        raise ValueError(f"serpentine must be a bool, got {serpentine!r}")
    return _diffuse(image, serpentine=serpentine)


def compare_jarvis_judice_ninke(image, serpentine=False):
    """This dither vs plain threshold: mean / MSE / block-MSE stats."""
    image = _validate_image(image)
    return _compare(image, jarvis_judice_ninke_dither(image, serpentine=serpentine))

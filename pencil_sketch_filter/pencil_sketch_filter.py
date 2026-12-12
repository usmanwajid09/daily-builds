"""Pencil-sketch filter via colour-dodge blending.

Classic recipe: convert to grayscale, invert, blur the inverted image, then
colour-dodge blend the grayscale with the blurred inverse:

    sketch = gray / (1 - blur(1 - gray))      (clipped to [0, 1])

Flat areas come out near-white (blank paper), edges and texture leave dark
strokes.  A colour variant dodge-blends each channel against the blurred
inverted grayscale, keeping a washed-out tint of the original colours.
Images may be uint8 (0-255) or float in [0, 1]; output scale matches input.
"""
import numpy as np


def _validate(image):
    img = np.asarray(image)
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise ValueError(f"image must be HxW or HxWx3, got shape {img.shape}")
    if min(img.shape[:2]) < 3:
        raise ValueError(f"image must be at least 3x3, got shape {img.shape}")
    if not np.all(np.isfinite(img.astype(float))):
        raise ValueError("image contains non-finite values")
    if np.issubdtype(img.dtype, np.floating) and (
            img.min() < -1e-9 or img.max() > 1 + 1e-9):
        raise ValueError("float images must lie in [0, 1]")
    return img


def _to_unit(img):
    if img.dtype == np.uint8:
        return img.astype(float) / 255.0, True
    return img.astype(float), False


def _from_unit(img, was_uint8):
    img = np.clip(img, 0.0, 1.0)
    if was_uint8:
        return np.round(img * 255).astype(np.uint8)
    return img


def to_grayscale(image):
    """Rec. 601 luminance; 2-D input is returned as float unchanged in scale."""
    img = np.asarray(image)
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise ValueError(f"image must be HxW or HxWx3, got shape {img.shape}")
    if img.ndim == 2:
        return img.astype(float)
    return img.astype(float) @ np.array([0.299, 0.587, 0.114])


def gaussian_kernel(sigma):
    """1-D Gaussian kernel truncated at 3 sigma, normalised to sum 1."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-x ** 2 / (2 * sigma ** 2))
    return kernel / kernel.sum()


def gaussian_blur(image, sigma=5.0):
    """Separable Gaussian blur of a 2-D or HxWx3 float image (edge padding)."""
    img = np.asarray(image, dtype=float)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {img.shape}")
    kernel = gaussian_kernel(sigma)
    radius = len(kernel) // 2
    out = img
    for axis in (1, 0):  # horizontal then vertical
        pad_width = [(0, 0)] * out.ndim
        pad_width[axis] = (radius, radius)
        padded = np.pad(out, pad_width, mode="edge")
        out = np.apply_along_axis(
            lambda line: np.convolve(line, kernel, mode="valid"),
            axis, padded)
    return out


def dodge_blend(front, back):
    """Colour-dodge blend of two same-shape arrays in [0, 1].

    result = back / (1 - front), clipped; where front is 1 the result is 1
    (fully dodged to white) unless back is 0.
    """
    front = np.asarray(front, dtype=float)
    back = np.asarray(back, dtype=float)
    if front.shape != back.shape:
        raise ValueError(f"shape mismatch: {front.shape} vs {back.shape}")
    if front.min() < 0 or front.max() > 1 or back.min() < 0 or back.max() > 1:
        raise ValueError("dodge_blend inputs must lie in [0, 1]")
    denom = 1.0 - front
    result = np.where(denom <= 1e-9, 1.0, back / np.maximum(denom, 1e-9))
    result = np.where(back <= 1e-9, 0.0, result)
    return np.clip(result, 0.0, 1.0)


def pencil_sketch(image, sigma=5.0, shade=1.0):
    """Grayscale pencil sketch of an HxW or HxWx3 image.

    ``sigma`` controls stroke softness (blur of the inverted grayscale);
    ``shade`` > 1 darkens strokes, < 1 lightens them (applied as a gamma on
    the result).  Returns a 2-D image in the input's scale.
    """
    img = _validate(image)
    if shade <= 0:
        raise ValueError("shade must be positive")
    unit, was_uint8 = _to_unit(img)
    gray = to_grayscale(unit) if unit.ndim == 3 else unit
    blurred_inverse = gaussian_blur(1.0 - gray, sigma=sigma)
    sketch = dodge_blend(blurred_inverse, gray)
    if shade != 1.0:
        sketch = sketch ** shade
    return _from_unit(sketch, was_uint8)


def colour_pencil_sketch(image, sigma=5.0, shade=1.0):
    """Colour pencil sketch: each channel dodged by the blurred inverse gray.

    Keeps a pale tint of the original colours on the paper-white sketch.
    Input must be HxWx3.
    """
    img = _validate(image)
    if img.ndim != 3:
        raise ValueError("colour_pencil_sketch needs an HxWx3 image")
    if shade <= 0:
        raise ValueError("shade must be positive")
    unit, was_uint8 = _to_unit(img)
    gray = to_grayscale(unit)
    blurred_inverse = gaussian_blur(1.0 - gray, sigma=sigma)
    channels = [dodge_blend(blurred_inverse, unit[..., c]) for c in range(3)]
    sketch = np.stack(channels, axis=-1)
    if shade != 1.0:
        sketch = sketch ** shade
    return _from_unit(sketch, was_uint8)

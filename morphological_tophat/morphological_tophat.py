"""Grayscale morphology and top-hat transforms (numpy only).

Images are 2-D float arrays in [0, 1]; uint8 images are converted by /255.
A flat structuring element is a 2-D binary array (or an odd size + shape).
Border handling replicates edge pixels, so constant images are invariant.
"""
import numpy as np

def _as_image(image):
    a = np.asarray(image)
    if a.ndim != 2 or a.size == 0:
        raise ValueError("image must be a non-empty 2-D array")
    if a.dtype == np.uint8:
        return a.astype(float) / 255.0
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise ValueError("image must contain only finite values")
    if a.min() < 0.0 or a.max() > 1.0:
        raise ValueError("float image values must lie in [0, 1]")
    return a

def make_structuring_element(size=3, shape="square"):
    """Return a flat binary structuring element of odd ``size``."""
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if shape not in ("square", "cross", "disk"):
        raise ValueError("shape must be 'square', 'cross' or 'disk'")
    r = size // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    if shape == "square":
        return np.ones((size, size), dtype=bool)
    if shape == "cross":
        return (yy == 0) | (xx == 0)
    return (yy ** 2 + xx ** 2) <= r ** 2 + 0.5

def _as_se(se, shape="square"):
    if se is None:
        return make_structuring_element(3, shape)
    if isinstance(se, (int, np.integer)):
        return make_structuring_element(int(se), shape)
    a = np.asarray(se)
    if a.ndim != 2 or a.size == 0 or a.shape[0] % 2 == 0 or a.shape[1] % 2 == 0:
        raise ValueError("structuring element must be 2-D with odd dimensions")
    a = a.astype(bool)
    if not a.any() or not a[a.shape[0] // 2, a.shape[1] // 2]:
        raise ValueError("structuring element must include its centre")
    return a

def _morph(image, se, op):
    img = _as_image(image)
    se = _as_se(se)
    ph, pw = se.shape[0] // 2, se.shape[1] // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    h, w = img.shape
    views = [padded[i:i + h, j:j + w]
             for i in range(se.shape[0]) for j in range(se.shape[1]) if se[i, j]]
    return op(np.stack(views), axis=0)

def erode(image, se=None):
    """Grayscale erosion: minimum over the structuring element."""
    return _morph(image, se, np.min)

def dilate(image, se=None):
    """Grayscale dilation: maximum over the structuring element."""
    return _morph(image, se, np.max)

def opening(image, se=None):
    """Erosion then dilation; removes bright features smaller than the SE."""
    return dilate(erode(image, se), se)

def closing(image, se=None):
    """Dilation then erosion; removes dark features smaller than the SE."""
    return erode(dilate(image, se), se)

def white_tophat(image, se=None):
    """image - opening(image): extracts small bright features."""
    img = _as_image(image)
    return np.clip(img - opening(img, se), 0.0, 1.0)

def blackhat(image, se=None):
    """closing(image) - image: extracts small dark features."""
    img = _as_image(image)
    return np.clip(closing(img, se) - img, 0.0, 1.0)

black_tophat = blackhat
tophat_transform = white_tophat

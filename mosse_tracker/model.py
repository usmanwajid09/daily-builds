"""MOSSE correlation-filter tracker, numpy only.

MOSSE (Minimum Output Sum of Squared Error, Bolme et al. 2010)
learns a correlation filter from a single frame: given the image
patch around the target and a desired Gaussian response peaked at
the target centre, the filter is

    H = sum(G * conj(F)) / sum(F * conj(F))

in the Fourier domain, where F is the FFT of the pre-processed patch
(log transform, zero mean / unit variance, cosine window) and G the
FFT of the Gaussian peak.  Tracking correlates the filter with the
patch at the last known position; the response peak gives the new
centre.  The filter is updated online with a learning rate so it
adapts as the target changes.

Only numpy (FFT) is used; there is no OpenCV dependency.
"""

import numpy as np

__all__ = ["MosseTracker", "box_iou", "track_sequence"]


def _as_float_image(image):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be a 2-D array, got shape {image.shape}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not np.isfinite(image).all():
        raise ValueError("image must contain only finite values")
    return image


def _validate_bbox(bbox, shape):
    if len(bbox) != 4:
        raise ValueError(f"bbox must be (x, y, w, h), got {bbox!r}")
    x, y, w, h = (int(v) for v in bbox)
    if w < 1 or h < 1:
        raise ValueError(f"bbox width and height must be >= 1, got {(w, h)}")
    if x < 0 or y < 0 or x + w > shape[1] or y + h > shape[0]:
        raise ValueError(f"bbox {bbox} must lie inside the image of shape {shape}")
    return x, y, w, h


def _cosine_window(shape):
    rows = np.hanning(shape[0])
    cols = np.hanning(shape[1])
    window = np.outer(rows, cols)
    return window


def _gaussian_peak(shape, sigma=2.0):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    cy, cx = shape[0] // 2, shape[1] // 2
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2))


def _extract_patch(frame, center_row, center_col, size):
    """Extract a ``size`` x ``size`` patch centred at the given point.

    Out-of-bounds area is filled by edge replication.
    """
    if size < 1:
        raise ValueError(f"patch size must be >= 1, got {size}")
    half = size // 2
    padded = np.pad(frame, half, mode="edge")
    # Top-left corner of the patch in padded coordinates.
    top = int(round(center_row)) + half - size // 2
    left = int(round(center_col)) + half - size // 2
    return padded[top:top + size, left:left + size]


def _preprocess(patch, window):
    logged = np.log1p(np.clip(patch, 0.0, None))
    logged = (logged - logged.mean()) / (logged.std() + 1e-6)
    return logged * window


def box_iou(box_a, box_b):
    """Intersection over union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union


class MosseTracker:
    """A MOSSE correlation-filter tracker for one target."""

    def __init__(self, learning_rate=0.125, sigma=1.0, epsilon=1e-5):
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError(
                f"learning_rate must be in (0, 1], got {learning_rate}"
            )
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.learning_rate = learning_rate
        self.sigma = sigma
        self.epsilon = epsilon
        self._filter = None
        self._num = None
        self._den = None
        self._window = None
        self._gauss_fft = None
        self.center = None
        self.size = None
        self.patch_size = None

    def init(self, frame, bbox):
        """Initialise the filter from ``frame`` and ``bbox`` (x, y, w, h)."""
        frame = _as_float_image(frame)
        x, y, w, h = _validate_bbox(bbox, frame.shape)
        self.size = (w, h)
        self.center = (y + h / 2.0, x + w / 2.0)
        # Search patch is three times the target size (even, at least 8 px),
        # so the target stays in the flat middle of the cosine window
        # and small motions are measured without window bias.
        self.patch_size = max(8, 3 * max(w, h))
        if self.patch_size % 2:
            self.patch_size += 1
        self._window = _cosine_window((self.patch_size, self.patch_size))
        self._gauss_fft = np.fft.fft2(
            _gaussian_peak((self.patch_size, self.patch_size), self.sigma)
        )
        patch = _extract_patch(frame, self.center[0], self.center[1],
                               self.patch_size)
        features = np.fft.fft2(_preprocess(patch, self._window))
        self._num = self._gauss_fft * np.conj(features)
        self._den = features * np.conj(features)
        self._filter = self._num / (self._den + self.epsilon)
        return self.bbox()

    def update(self, frame):
        """Track one frame; returns the new ``(x, y, w, h)`` bbox."""
        if self._filter is None:
            raise RuntimeError("call init() before update()")
        frame = _as_float_image(frame)
        patch = _extract_patch(frame, self.center[0], self.center[1],
                               self.patch_size)
        features = np.fft.fft2(_preprocess(patch, self._window))
        response = np.real(np.fft.ifft2(self._filter * features))
        peak_row, peak_col = np.unravel_index(
            np.argmax(response), response.shape
        )
        # The desired response is centred in the patch, so the peak
        # sits at the patch centre when the target has not moved.
        # Displacement is the wrapped offset from that centre.
        cy, cx = response.shape[0] // 2, response.shape[1] // 2
        dy = peak_row - cy
        dx = peak_col - cx
        if dy > response.shape[0] // 2:
            dy -= response.shape[0]
        elif dy < -response.shape[0] // 2:
            dy += response.shape[0]
        if dx > response.shape[1] // 2:
            dx -= response.shape[1]
        elif dx < -response.shape[1] // 2:
            dx += response.shape[1]
        new_row = self.center[0] + dy
        new_col = self.center[1] + dx
        # Keep the centre inside the frame.
        new_row = min(max(new_row, 0.0), frame.shape[0] - 1.0)
        new_col = min(max(new_col, 0.0), frame.shape[1] - 1.0)
        self.center = (float(new_row), float(new_col))
        # Online update of the filter with the patch at the new centre.
        patch = _extract_patch(frame, self.center[0], self.center[1],
                               self.patch_size)
        features = np.fft.fft2(_preprocess(patch, self._window))
        eta = self.learning_rate
        self._num = (1.0 - eta) * self._num \
            + eta * self._gauss_fft * np.conj(features)
        self._den = (1.0 - eta) * self._den \
            + eta * features * np.conj(features)
        self._filter = self._num / (self._den + self.epsilon)
        return self.bbox()

    def bbox(self):
        """Current bounding box as integer ``(x, y, w, h)``."""
        if self.center is None:
            raise RuntimeError("call init() before bbox()")
        w, h = self.size
        x = int(round(self.center[1] - w / 2.0))
        y = int(round(self.center[0] - h / 2.0))
        return (x, y, w, h)


def track_sequence(frames, init_bbox, **kwargs):
    """Track ``init_bbox`` through a list of frames.

    Returns a list of ``(x, y, w, h)`` boxes, one per frame (the
    first is the initialisation box).
    """
    if len(frames) == 0:
        raise ValueError("frames must not be empty")
    tracker = MosseTracker(**kwargs)
    boxes = [tracker.init(frames[0], init_bbox)]
    for frame in frames[1:]:
        boxes.append(tracker.update(frame))
    return boxes

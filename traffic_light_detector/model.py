"""Traffic-light detection in synthetic scenes.

Colour segmentation (red / yellow / green) plus a circularity and
shape check on each connected component. Returns the light state and
bounding box for every light found. Pure numpy, no OpenCV.
"""
import numpy as np
from collections import deque

# RGB thresholds for each lit colour (bright channel high, others low).
_COLOR_RULES = {
    "red":    lambda r, g, b: (r > 150) & (g < 100) & (b < 100),
    "yellow": lambda r, g, b: (r > 150) & (g > 150) & (b < 100),
    "green":  lambda r, g, b: (g > 150) & (r < 100) & (b < 100),
}

# A perfect filled circle covers pi/4 (~0.785) of its bounding box.
_CIRCLE_FILL = 0.7853981634


def _label_components(mask):
    """4-connected component labelling. Returns list of (ys, xs) pixel lists."""
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or seen[y, x]:
                continue
            queue = deque([(y, x)])
            seen[y, x] = True
            pixels = []
            while queue:
                cy, cx = queue.popleft()
                pixels.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx),
                               (cy, cx - 1), (cy, cx + 1)):
                    if (0 <= ny < height and 0 <= nx < width
                            and mask[ny, nx] and not seen[ny, nx]):
                        seen[ny, nx] = True
                        queue.append((ny, nx))
            components.append(pixels)
    return components


def _circularity_score(pixels, bbox):
    """How circle-like a component is: fill ratio near pi/4, bbox near square."""
    _, _, w, h = bbox
    area = len(pixels)
    fill = area / float(w * h)
    fill_score = max(0.0, 1.0 - abs(fill - _CIRCLE_FILL) / _CIRCLE_FILL)
    aspect = min(w, h) / float(max(w, h))
    return 0.5 * fill_score + 0.5 * aspect


class TrafficLightDetector:
    """Detect lit traffic lights in an RGB image (numpy uint8 array)."""

    def __init__(self, min_area=20, min_confidence=0.35):
        if not isinstance(min_area, int) or min_area <= 0:
            raise ValueError("min_area must be a positive integer")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")
        self.min_area = min_area
        self.min_confidence = min_confidence

    @staticmethod
    def _validate(image):
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("image must be an HxWx3 array, got shape %s"
                             % (arr.shape,))
        if arr.size == 0:
            raise ValueError("image must not be empty")
        return arr.astype(np.uint8)

    def detect(self, image):
        """Return a list of detections, highest confidence first.

        Each detection is a dict: state ('red'/'yellow'/'green'),
        bbox (x, y, w, h), area (pixels) and confidence (0..1).
        """
        img = self._validate(image)
        red = img[:, :, 0].astype(int)
        green = img[:, :, 1].astype(int)
        blue = img[:, :, 2].astype(int)
        detections = []
        for state, rule in _COLOR_RULES.items():
            mask = rule(red, green, blue)
            for pixels in _label_components(mask):
                area = len(pixels)
                if area < self.min_area:
                    continue
                ys = [p[0] for p in pixels]
                xs = [p[1] for p in pixels]
                x0, x1 = min(xs), max(xs)
                y0, y1 = min(ys), max(ys)
                bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)
                circularity = _circularity_score(pixels, bbox)
                size_score = min(1.0, area / 200.0)
                confidence = round(0.6 * circularity + 0.4 * size_score, 4)
                if confidence < self.min_confidence:
                    continue
                detections.append({
                    "state": state,
                    "bbox": bbox,
                    "area": area,
                    "confidence": confidence,
                })
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def detect_state(self, image):
        """Return the state of the most confident light, or None."""
        detections = self.detect(image)
        return detections[0]["state"] if detections else None

"""Simple facial landmark detection on synthetic faces.

numpy + stdlib only (no scipy / cv2 / matplotlib).

Pipeline
--------
1. ``detect_skin_mask`` -- skin pixels by simple RGB rules.
2. ``find_face_bbox`` -- bounding box of the largest connected skin
   region (flood-fill / BFS connected-components labelling).
3. ``detect_landmarks`` -- inside the face box, dark pixels in the
   upper third give the two eye centres (split into left/right halves),
   the nose tip is the box centre at ~55% height, and dark pixels in
   the lower third give the mouth corners and centre.

``make_synthetic_face`` draws a known synthetic face (skin ellipse,
dark eye ellipses, nose shading, dark mouth) together with its ground
truth landmark positions, so the demo and tests can measure error.
"""

from collections import deque

import numpy as np

__all__ = [
    "detect_landmarks",
    "detect_skin_mask",
    "find_face_bbox",
    "make_synthetic_face",
]


def _validate_image(image):
    """Validate an HxWx3 image; return it as a uint8 ndarray."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a numpy array, got "
                         f"{type(image).__name__}")
    if image.ndim != 3:
        raise ValueError(f"image must be 3D (HxWx3), got {image.ndim}D "
                         f"with shape {image.shape}")
    if image.shape[2] != 3:
        raise ValueError("image must have 3 channels (RGB), got "
                         f"{image.shape[2]}")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("image must be non-empty (height and width > 0)")
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        return np.clip(image, 0, 255).astype(np.uint8)
    raise ValueError(f"image dtype must be uint8 or float, got {image.dtype}")


def detect_skin_mask(image):
    """Return a bool mask of skin pixels via simple RGB rules.

    A pixel counts as skin when R > 95, G > 40, B > 20, R > G > B and
    R - B > 15.
    """
    img = _validate_image(image)
    r = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    b = img[:, :, 2].astype(np.int16)
    return ((r > 95) & (g > 40) & (b > 20)
            & (r > g) & (g > b) & ((r - b) > 15))


def _largest_component(mask):
    """Largest 4-connected component of a bool mask (BFS flood fill).

    Returns a bool mask of that component, or None if the mask is empty.
    """
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    best = None
    best_size = 0
    for sr in range(h):
        for sc in range(w):
            if not mask[sr, sc] or visited[sr, sc]:
                continue
            queue = deque([(sr, sc)])
            visited[sr, sc] = True
            component = [(sr, sc)]
            while queue:
                r, c = queue.popleft()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if (0 <= nr < h and 0 <= nc < w
                            and mask[nr, nc] and not visited[nr, nc]):
                        visited[nr, nc] = True
                        queue.append((nr, nc))
                        component.append((nr, nc))
            if len(component) > best_size:
                best_size = len(component)
                best = component
    if best is None:
        return None
    out = np.zeros((h, w), dtype=bool)
    rows, cols = zip(*best)
    out[np.array(rows), np.array(cols)] = True
    return out


def find_face_bbox(mask):
    """Bounding box (r0, c0, r1, c1) of the largest connected skin region.

    r1 / c1 are exclusive bounds (like a numpy slice). Raises
    ValueError("no face detected") when the mask has no skin pixels.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("mask must be a 2D numpy array")
    if mask.size == 0:
        raise ValueError("no face detected")
    component = _largest_component(mask.astype(bool))
    if component is None:
        raise ValueError("no face detected")
    rows, cols = np.nonzero(component)
    return (int(rows.min()), int(cols.min()),
            int(rows.max()) + 1, int(cols.max()) + 1)


def _centroid(rows, cols):
    return (float(np.mean(rows)), float(np.mean(cols)))


def detect_landmarks(image):
    """Detect facial landmarks in an HxWx3 uint8 (or float) RGB image.

    Returns a dict with keys ``'left_eye'``, ``'right_eye'``,
    ``'nose_tip'``, ``'mouth_left'``, ``'mouth_right'``,
    ``'mouth_center'`` (each an ``(row, col)`` float tuple) plus
    ``'face_bbox'`` as ``(r0, c0, r1, c1)``.

    Raises ValueError("no face detected") when no skin region is found.
    """
    img = _validate_image(image)
    mask = detect_skin_mask(img)
    if not mask.any():
        raise ValueError("no face detected")
    r0, c0, r1, c1 = find_face_bbox(mask)
    face_h = r1 - r0
    face_w = c1 - c0
    mid_c = (c0 + c1) / 2.0

    # Luminance and a "dark pixel" threshold relative to the face mean.
    lum = (0.299 * img[:, :, 0].astype(np.float64)
           + 0.587 * img[:, :, 1].astype(np.float64)
           + 0.114 * img[:, :, 2].astype(np.float64))
    face_mean = float(np.mean(lum[r0:r1, c0:c1][mask[r0:r1, c0:c1]]))
    # Dark pixels inside the face: dark features (eyes, mouth) are not
    # skin-coloured, so they are holes in the skin mask. Flood-fill the
    # exterior (non-skin pixels reachable from the bbox border) and
    # treat everything else inside the bbox as face interior; the
    # background corners are exterior and get excluded this way.
    face_slice = mask[r0:r1, c0:c1]
    exterior = np.zeros(face_slice.shape, dtype=bool)
    queue = deque()
    for r in range(face_h):
        for c in (0, face_w - 1):
            if not face_slice[r, c] and not exterior[r, c]:
                exterior[r, c] = True
                queue.append((r, c))
    for c in range(face_w):
        for r in (0, face_h - 1):
            if not face_slice[r, c] and not exterior[r, c]:
                exterior[r, c] = True
                queue.append((r, c))
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if (0 <= nr < face_h and 0 <= nc < face_w
                    and not face_slice[nr, nc] and not exterior[nr, nc]):
                exterior[nr, nc] = True
                queue.append((nr, nc))
    interior = ~exterior
    dark = np.zeros_like(mask)
    dark[r0:r1, c0:c1] = (lum[r0:r1, c0:c1] < 0.7 * face_mean) & interior

    # --- Eyes: dark pixels in the upper third, split left / right. ---
    eye_r1 = r0 + face_h // 3
    upper = dark[r0:eye_r1, c0:c1]
    eye_rows, eye_cols = np.nonzero(upper)
    eye_rows = eye_rows + r0
    eye_cols = eye_cols + c0
    left_sel = eye_cols < mid_c
    right_sel = ~left_sel
    if left_sel.any():
        left_eye = _centroid(eye_rows[left_sel], eye_cols[left_sel])
    else:  # fallback: geometric guess
        left_eye = (r0 + 0.30 * face_h, c0 + 0.30 * face_w)
    if right_sel.any():
        right_eye = _centroid(eye_rows[right_sel], eye_cols[right_sel])
    else:
        right_eye = (r0 + 0.30 * face_h, c0 + 0.70 * face_w)

    # --- Nose tip: centre of the face box at ~55% height. ---
    nose_tip = (r0 + 0.55 * face_h, mid_c)

    # --- Mouth: dark pixels in the lower third. ---
    mouth_r0 = r0 + (2 * face_h) // 3
    lower = dark[mouth_r0:r1, c0:c1]
    m_rows, m_cols = np.nonzero(lower)
    m_rows = m_rows + mouth_r0
    m_cols = m_cols + c0
    if len(m_rows) == 0:
        mouth_left = (r0 + 0.83 * face_h, c0 + 0.40 * face_w)
        mouth_right = (r0 + 0.83 * face_h, c0 + 0.60 * face_w)
        mouth_center = (r0 + 0.83 * face_h, mid_c)
    else:
        mouth_left = (float(m_rows[np.argmin(m_cols)]),
                      float(m_cols.min()))
        mouth_right = (float(m_rows[np.argmax(m_cols)]),
                       float(m_cols.max()))
        mouth_center = _centroid(m_rows, m_cols)

    return {
        "left_eye": left_eye,
        "right_eye": right_eye,
        "nose_tip": nose_tip,
        "mouth_left": mouth_left,
        "mouth_right": mouth_right,
        "mouth_center": mouth_center,
        "face_bbox": (r0, c0, r1, c1),
    }


def _draw_ellipse(img, centre, radii, colour):
    """Fill an axis-aligned ellipse in-place on an HxWx3 uint8 image."""
    h, w, _ = img.shape
    cr, cc = centre
    rr, cc_grid = np.mgrid[0:h, 0:w]
    inside = (((rr - cr) / radii[0]) ** 2
              + ((cc_grid - cc) / radii[1]) ** 2) <= 1.0
    img[inside] = colour


def make_synthetic_face(height=120, width=100, seed=0):
    """Draw a synthetic face and return ``(image, ground_truth)``.

    The face is a skin-coloured ellipse on a non-skin background, with
    dark eye ellipses, subtle nose shading and a dark mouth.
    ``ground_truth`` maps landmark names to ``(row, col)`` float tuples
    (``'left_eye'``, ``'right_eye'``, ``'nose_tip'``, ``'mouth_left'``,
    ``'mouth_right'``, ``'mouth_center'``). ``seed`` is accepted for a
    stable API; the drawing itself is deterministic.
    """
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    rng = np.random.default_rng(seed)  # noqa: F841 (stable API, unused)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (40, 70, 130)  # non-skin background

    centre_r, centre_c = height // 2, width // 2
    ry, rx = int(0.34 * height), int(0.36 * width)
    eye_r = centre_r - int(0.15 * height)
    eye_dc = int(0.15 * width)
    mouth_r = centre_r + int(0.17 * height)
    mouth_hw = int(0.10 * width)

    _draw_ellipse(image, (centre_r, centre_c), (ry, rx), (220, 170, 130))
    _draw_ellipse(image, (eye_r, centre_c - eye_dc), (3, 5), (30, 30, 30))
    _draw_ellipse(image, (eye_r, centre_c + eye_dc), (3, 5), (30, 30, 30))
    # Nose shading: darker than skin but above the dark-pixel threshold.
    nose_r = int(centre_r - ry + 0.55 * 2 * ry)
    _draw_ellipse(image, (nose_r, centre_c), (3, 2), (190, 140, 105))
    _draw_ellipse(image, (mouth_r, centre_c), (3, mouth_hw), (40, 20, 20))

    truth = {
        "left_eye": (float(eye_r), float(centre_c - eye_dc)),
        "right_eye": (float(eye_r), float(centre_c + eye_dc)),
        "nose_tip": (float(nose_r), float(centre_c)),
        "mouth_left": (float(mouth_r), float(centre_c - mouth_hw)),
        "mouth_right": (float(mouth_r), float(centre_c + mouth_hw)),
        "mouth_center": (float(mouth_r), float(centre_c)),
    }
    return image, truth

"""Simplified KAZE-like feature detection (educational, not OpenCV KAZE).

Pipeline: Perona-Malik nonlinear diffusion builds a scale space (edges are
preserved better than with Gaussian blur), a Hessian-determinant response is
computed at each level, keypoints are local maxima (non-maximum suppression
in space and across adjacent scales), and each keypoint gets a simple
gradient-orientation histogram descriptor.  This omits much of real KAZE
(additive operator splitting, contrast-factor estimation from the gradient
histogram, sub-pixel refinement, M-SURF descriptors, scale-normalised
derivatives with proper evolution times), so do not expect matching quality
comparable to a production implementation.
"""
import numpy as np


def _validate_image(image):
    img = np.asarray(image, dtype=float)
    if img.ndim != 2:
        raise ValueError(f"image must be 2-D grayscale, got shape {img.shape}")
    if img.shape[0] < 5 or img.shape[1] < 5:
        raise ValueError(f"image must be at least 5x5, got shape {img.shape}")
    if not np.all(np.isfinite(img)):
        raise ValueError("image contains non-finite values")
    return img


def perona_malik_diffusion(image, iterations=10, kappa=30.0, gamma=0.15):
    """Edge-preserving nonlinear diffusion (Perona & Malik, 1990).

    Conductance c = 1 / (1 + (|grad|/kappa)^2): diffusion is strong in flat
    regions and weak across strong edges.  ``gamma`` must be <= 0.25 for the
    explicit 4-neighbour scheme to be stable.
    """
    img = _validate_image(image).copy()
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError("iterations must be a non-negative integer")
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    if not (0 < gamma <= 0.25):
        raise ValueError("gamma must be in (0, 0.25] for stability")
    for _ in range(iterations):
        padded = np.pad(img, 1, mode="edge")
        centre = padded[1:-1, 1:-1]
        update = np.zeros_like(img)
        for neighbour in (padded[:-2, 1:-1], padded[2:, 1:-1],
                          padded[1:-1, :-2], padded[1:-1, 2:]):
            diff = neighbour - centre
            conductance = 1.0 / (1.0 + (diff / kappa) ** 2)
            update += conductance * diff
        img = centre + gamma * update
    return img


def nonlinear_scale_space(image, n_levels=4, iterations_per_level=5,
                          kappa=30.0, gamma=0.15):
    """Return a list of ``n_levels`` progressively diffused images.

    Level 0 is the original; each later level diffuses the previous one
    further, so features survive longer than under Gaussian blur.
    """
    img = _validate_image(image)
    if not isinstance(n_levels, (int, np.integer)) or n_levels < 1:
        raise ValueError("n_levels must be a positive integer")
    levels = [img.copy()]
    for _ in range(n_levels - 1):
        levels.append(perona_malik_diffusion(
            levels[-1], iterations=iterations_per_level,
            kappa=kappa, gamma=gamma))
    return levels


def hessian_response(image):
    """Hessian determinant Lxx*Lyy - Lxy^2 via central finite differences."""
    img = _validate_image(image)
    padded = np.pad(img, 1, mode="edge")
    lxx = padded[1:-1, 2:] - 2 * img + padded[1:-1, :-2]
    lyy = padded[2:, 1:-1] - 2 * img + padded[:-2, 1:-1]
    lxy = (padded[2:, 2:] - padded[2:, :-2]
           - padded[:-2, 2:] + padded[:-2, :-2]) / 4.0
    return lxx * lyy - lxy ** 2


def _nms_3x3(response):
    """Boolean mask of strict 3x3 spatial maxima (borders excluded)."""
    padded = np.pad(response, 1, mode="constant",
                    constant_values=-np.inf)
    centre = padded[1:-1, 1:-1]
    keep = np.ones(response.shape, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            keep &= centre > padded[dy:dy + response.shape[0],
                                    dx:dx + response.shape[1]]
    keep[[0, -1], :] = False
    keep[:, [0, -1]] = False
    return keep


def detect_keypoints(image, n_levels=4, threshold_ratio=0.01,
                     max_keypoints=200, kappa=30.0):
    """Detect keypoints; returns (coords (N,2) as (y,x), responses, scales)."""
    img = _validate_image(image)
    if not (0 <= threshold_ratio < 1):
        raise ValueError("threshold_ratio must be in [0, 1)")
    if not isinstance(max_keypoints, (int, np.integer)) or max_keypoints < 1:
        raise ValueError("max_keypoints must be a positive integer")
    levels = nonlinear_scale_space(img, n_levels=n_levels, kappa=kappa)
    responses = [hessian_response(level) for level in levels]
    # Scale-normalise crudely: later levels have seen more diffusion time.
    responses = [r * (i + 1) ** 2 for i, r in enumerate(responses)]
    peak = max(float(r.max()) for r in responses)
    if peak <= 0:
        return (np.empty((0, 2), dtype=int), np.empty(0), np.empty(0, dtype=int))
    threshold = threshold_ratio * peak
    candidates = []
    for i, resp in enumerate(responses):
        mask = _nms_3x3(resp) & (resp > threshold)
        # Suppress points beaten by the same location in an adjacent scale.
        if i > 0:
            mask &= resp >= responses[i - 1]
        if i < len(responses) - 1:
            mask &= resp >= responses[i + 1]
        ys, xs = np.nonzero(mask)
        for y, x in zip(ys, xs):
            candidates.append((float(resp[y, x]), int(y), int(x), i))
    candidates.sort(reverse=True)
    candidates = candidates[:max_keypoints]
    if not candidates:
        return (np.empty((0, 2), dtype=int), np.empty(0), np.empty(0, dtype=int))
    coords = np.array([[c[1], c[2]] for c in candidates], dtype=int)
    resp = np.array([c[0] for c in candidates])
    scales = np.array([c[3] for c in candidates], dtype=int)
    return coords, resp, scales


def compute_descriptors(image, coords, patch_size=16, cells=4, bins=8):
    """Gradient-orientation histogram descriptor per keypoint.

    The patch around each keypoint is split into ``cells`` x ``cells``
    sub-regions, each contributing a ``bins``-bin orientation histogram
    weighted by gradient magnitude.  Descriptors are L2-normalised, clipped
    at 0.2 (SIFT-style) and renormalised.  Out-of-image patch parts are
    edge-padded.
    """
    img = _validate_image(image)
    coords = np.asarray(coords)
    if coords.size == 0:
        return np.empty((0, cells * cells * bins))
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError(f"coords must have shape (N, 2), got {coords.shape}")
    if patch_size < cells or patch_size % cells != 0:
        raise ValueError("patch_size must be a multiple of cells")
    if bins < 2:
        raise ValueError("bins must be at least 2")
    gy, gx = np.gradient(img)
    magnitude = np.hypot(gx, gy)
    orientation = np.mod(np.arctan2(gy, gx), 2 * np.pi)
    half = patch_size // 2
    cell = patch_size // cells
    mag_pad = np.pad(magnitude, half, mode="edge")
    ori_pad = np.pad(orientation, half, mode="edge")
    descriptors = []
    for y, x in coords:
        if not (0 <= y < img.shape[0] and 0 <= x < img.shape[1]):
            raise ValueError(f"keypoint {(y, x)} lies outside the image")
        # In padded coordinates the keypoint sits at (y+half, x+half).
        m_patch = mag_pad[y:y + patch_size, x:x + patch_size]
        o_patch = ori_pad[y:y + patch_size, x:x + patch_size]
        hist = np.zeros((cells, cells, bins))
        bin_idx = np.minimum((o_patch / (2 * np.pi) * bins).astype(int), bins - 1)
        for cy in range(cells):
            for cx in range(cells):
                m_cell = m_patch[cy * cell:(cy + 1) * cell,
                                 cx * cell:(cx + 1) * cell]
                b_cell = bin_idx[cy * cell:(cy + 1) * cell,
                                 cx * cell:(cx + 1) * cell]
                np.add.at(hist[cy, cx], b_cell.ravel(), m_cell.ravel())
        desc = hist.ravel()
        norm = np.linalg.norm(desc)
        if norm > 0:
            desc = np.minimum(desc / norm, 0.2)
            desc = desc / max(np.linalg.norm(desc), 1e-12)
        descriptors.append(desc)
    return np.array(descriptors)


class SimplifiedKAZE:
    """Convenience wrapper: detect keypoints and describe them in one call."""

    def __init__(self, n_levels=4, threshold_ratio=0.01, max_keypoints=200,
                 kappa=30.0, patch_size=16):
        if patch_size < 4 or patch_size % 4 != 0:
            raise ValueError("patch_size must be a multiple of 4 and >= 4")
        self.n_levels = n_levels
        self.threshold_ratio = threshold_ratio
        self.max_keypoints = max_keypoints
        self.kappa = kappa
        self.patch_size = patch_size

    def detect_and_compute(self, image):
        """Return dict with coords, responses, scales and descriptors."""
        coords, responses, scales = detect_keypoints(
            image, n_levels=self.n_levels,
            threshold_ratio=self.threshold_ratio,
            max_keypoints=self.max_keypoints, kappa=self.kappa)
        descriptors = compute_descriptors(image, coords,
                                          patch_size=self.patch_size)
        return {"coords": coords, "responses": responses,
                "scales": scales, "descriptors": descriptors}

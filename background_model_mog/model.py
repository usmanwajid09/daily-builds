"""Mixture-of-Gaussians (MoG) background model (Stauffer & Grimson).

Each pixel is modelled by ``K`` Gaussians (weight, mean, variance).
A new frame is foreground at a pixel when its value matches none of
the Gaussians that currently describe the background.  Background
components are the highest-ranked Gaussians (by weight / standard
deviation) whose cumulative weight exceeds ``bg_threshold``.

Per frame, for every pixel:

- a Gaussian matches when ``|x - mean| <= match_sigma * std``;
- matched Gaussians update their mean/variance with learning rate
  ``alpha`` and gain weight, unmatched ones lose weight;
- if nothing matches, the weakest Gaussian is replaced by one
  centred on the new value.

Only numpy is used; there is no OpenCV dependency.
"""

import numpy as np

__all__ = ["MoGBackgroundModel"]


class MoGBackgroundModel:
    """Per-pixel mixture-of-Gaussians background model.

    Parameters
    ----------
    height, width : image size the model is built for.
    n_gaussians : Gaussians kept per pixel (K).
    alpha : learning rate in (0, 1); how fast the model adapts.
    bg_threshold : cumulative weight (in (0, 1]) that defines the
        background components.
    match_sigma : a value matches a Gaussian when it lies within this
        many standard deviations of its mean.
    init_variance : variance given to a fresh Gaussian.
    min_variance : floor that keeps variances from collapsing to zero.
    """

    def __init__(self, height, width, n_gaussians=3, alpha=0.05,
                 bg_threshold=0.7, match_sigma=2.5, init_variance=400.0,
                 min_variance=4.0):
        if height < 1 or width < 1:
            raise ValueError(
                f"height and width must be >= 1, got {height}x{width}")
        if n_gaussians < 1:
            raise ValueError(
                f"n_gaussians must be >= 1, got {n_gaussians}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0.0 < bg_threshold <= 1.0):
            raise ValueError(
                f"bg_threshold must be in (0, 1], got {bg_threshold}")
        if match_sigma <= 0:
            raise ValueError(
                f"match_sigma must be positive, got {match_sigma}")
        if init_variance <= 0 or min_variance <= 0:
            raise ValueError("variances must be positive")
        self.height = int(height)
        self.width = int(width)
        self.n_gaussians = int(n_gaussians)
        self.alpha = float(alpha)
        self.bg_threshold = float(bg_threshold)
        self.match_sigma = float(match_sigma)
        self.init_variance = float(init_variance)
        self.min_variance = float(min_variance)
        self._initialised = False
        self.weights = None
        self.means = None
        self.variances = None

    @property
    def initialised(self):
        return self._initialised

    def _validate_frame(self, frame):
        frame = np.asarray(frame, dtype=float)
        if frame.ndim != 2:
            raise ValueError(
                f"frame must be a 2-D array, got shape {frame.shape}")
        if frame.shape != (self.height, self.width):
            raise ValueError(
                f"frame shape {frame.shape} does not match model "
                f"shape {(self.height, self.width)}")
        if frame.size == 0:
            raise ValueError("frame must not be empty")
        if not np.isfinite(frame).all():
            raise ValueError("frame must contain only finite values")
        return frame

    def initialize(self, frame):
        """Seed every pixel's Gaussians from a single frame."""
        frame = self._validate_frame(frame)
        k = self.n_gaussians
        self.means = np.repeat(frame[:, :, None], k, axis=2)
        self.variances = np.full((self.height, self.width, k),
                                 self.init_variance)
        self.weights = np.full((self.height, self.width, k), 1.0 / k)
        self._initialised = True

    def _rank(self):
        """Gaussians per pixel ranked by weight / std, best first."""
        score = self.weights / np.sqrt(self.variances)
        return np.argsort(-score, axis=2)

    def background_mask(self):
        """Boolean mask of which Gaussians currently count as background.

        Shape ``(H, W, K)`` in the model's internal (unsorted) order.
        """
        if not self._initialised:
            raise ValueError("model is not initialised; call initialize() "
                             "or update() with a first frame")
        order = self._rank()
        sorted_w = np.take_along_axis(self.weights, order, axis=2)
        cum = np.cumsum(sorted_w, axis=2)
        # Number of components needed for the cumulative weight to pass
        # the threshold (at least one).
        n_bg = np.sum(cum < self.bg_threshold, axis=2) + 1
        n_bg = np.minimum(n_bg, self.n_gaussians)
        positions = np.arange(self.n_gaussians)[None, None, :]
        is_bg_sorted = positions < n_bg[:, :, None]
        is_bg = np.empty_like(is_bg_sorted)
        np.put_along_axis(is_bg, order, is_bg_sorted, axis=2)
        return is_bg

    def update(self, frame):
        """Update the model with one frame; return the foreground mask.

        Returns a boolean array of shape ``(H, W)`` (True = foreground).
        The first call also initialises the model from that frame and
        returns an all-False mask (nothing is foreground yet).
        """
        frame = self._validate_frame(frame)
        if not self._initialised:
            self.initialize(frame)
            return np.zeros(frame.shape, dtype=bool)

        x = frame[:, :, None]
        std = np.sqrt(self.variances)
        match = np.abs(x - self.means) <= self.match_sigma * std
        any_match = match.any(axis=2)

        # Weight update: matched Gaussians gain alpha, the rest decay.
        self.weights = (1.0 - self.alpha) * self.weights \
            + self.alpha * match.astype(float)

        # Mean/variance update for matched Gaussians only.
        diff = x - self.means
        gaussian = np.exp(-0.5 * (diff / std) ** 2) \
            / (np.sqrt(2.0 * np.pi) * std)
        rho = self.alpha * gaussian
        rho = np.where(match, rho, 0.0)
        self.means = self.means + rho * diff
        self.variances = self.variances + rho * (diff ** 2 - self.variances)
        self.variances = np.maximum(self.variances, self.min_variance)

        # Pixels with no match: replace the weakest Gaussian.
        no_match = ~any_match
        if no_match.any():
            weakest = np.argmin(self.weights, axis=2)
            hw = np.where(no_match)
            k_idx = weakest[hw]
            self.means[hw[0], hw[1], k_idx] = frame[hw]
            self.variances[hw[0], hw[1], k_idx] = self.init_variance
            self.weights[hw[0], hw[1], k_idx] = 0.02

        # Normalise weights so they sum to one per pixel.
        self.weights = self.weights / self.weights.sum(axis=2, keepdims=True)

        is_bg = self.background_mask()
        matched_bg = np.logical_and(match, is_bg).any(axis=2)
        return ~matched_bg

    def foreground_fraction(self, mask):
        """Fraction of pixels marked foreground in ``mask``."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.height, self.width):
            raise ValueError(
                f"mask shape {mask.shape} does not match model shape "
                f"{(self.height, self.width)}")
        return float(mask.mean())

"""Bag of Visual Words (BoVW) image classification, numpy only.

Pipeline: (1) split each image into a grid of patches and describe each
patch by its normalised pixels plus mean/std; (2) cluster patch
descriptors from training images with k-means to form a visual
*codebook*; (3) encode an image as a normalised histogram over codebook
words (nearest centroid per patch); (4) classify by nearest neighbour
under chi-square histogram distance.
"""

import numpy as np


def _validate_image(image):
    if isinstance(image, (bool, str)) or image is None:
        raise ValueError("image must be a numeric numpy array")
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("image must be a numeric numpy array") from None
    if arr.ndim == 3:
        if arr.shape[2] != 3:
            raise ValueError(f"RGB image must have 3 channels, got shape {arr.shape}")
        arr = arr @ np.array([0.299, 0.587, 0.114])
    elif arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale or (H, W, 3) RGB, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _check_int(name, value, lo):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if int(value) < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value!r}")
    return int(value)


def extract_patch_descriptors(image, patch_size=8, stride=None):
    """Return (N, patch_size**2 + 2) descriptors from a patch grid.

    Each descriptor is the patch pixels scaled to [0, 1] (assuming
    0-255 input), mean-centred, plus [mean, std] summary features.
    """
    img = _validate_image(image)
    patch_size = _check_int("patch_size", patch_size, 2)
    stride = patch_size if stride is None else _check_int("stride", stride, 1)
    if img.shape[0] < patch_size or img.shape[1] < patch_size:
        raise ValueError(
            f"image {img.shape} is smaller than patch_size {patch_size}")
    descriptors = []
    for r in range(0, img.shape[0] - patch_size + 1, stride):
        for c in range(0, img.shape[1] - patch_size + 1, stride):
            patch = img[r:r + patch_size, c:c + patch_size] / 255.0
            descriptors.append(np.concatenate(
                [(patch - patch.mean()).ravel(), [patch.mean(), patch.std()]]))
    return np.array(descriptors, dtype=np.float64)


def kmeans(data, k, max_iter=100, seed=0):
    """K-means with k-means++ seeding; returns (centroids, labels)."""
    try:
        x = np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("data must be a numeric 2D array") from None
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"data must be a non-empty 2D array, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("data must contain only finite values")
    k = _check_int("k", k, 1)
    if k > x.shape[0]:
        raise ValueError(f"k={k} exceeds number of samples {x.shape[0]}")
    max_iter = _check_int("max_iter", max_iter, 1)
    rng = np.random.default_rng(seed)
    centroids = [x[rng.integers(x.shape[0])]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None, :] - np.array(centroids)[None]) ** 2).sum(axis=2), axis=1)
        total = d2.sum()
        if total == 0:
            centroids.append(x[rng.integers(x.shape[0])])
        else:
            centroids.append(x[rng.choice(x.shape[0], p=d2 / total)])
    centroids = np.array(centroids, dtype=np.float64)
    labels = np.zeros(x.shape[0], dtype=int)
    for _ in range(max_iter):
        dists = ((x[:, None, :] - centroids[None]) ** 2).sum(axis=2)
        new_labels = np.argmin(dists, axis=1)
        new_centroids = centroids.copy()
        for j in range(k):
            members = x[new_labels == j]
            if len(members):
                new_centroids[j] = members.mean(axis=0)
        converged = np.array_equal(new_labels, labels) and np.allclose(new_centroids, centroids)
        labels, centroids = new_labels, new_centroids
        if converged:
            break
    return centroids, labels


def build_codebook(images, k=16, patch_size=8, stride=None, seed=0):
    """Learn a visual codebook (k, D) from a list of training images."""
    if not isinstance(images, (list, tuple)) or len(images) == 0:
        raise ValueError("images must be a non-empty list of images")
    all_desc = np.vstack([extract_patch_descriptors(im, patch_size, stride)
                           for im in images])
    centroids, _ = kmeans(all_desc, k=k, seed=seed)
    return centroids


def encode_histogram(image, codebook, patch_size=8, stride=None):
    """Normalised BoVW histogram (sums to 1) of an image over codebook."""
    try:
        book = np.asarray(codebook, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("codebook must be a numeric 2D array") from None
    if book.ndim != 2 or book.shape[0] == 0:
        raise ValueError(f"codebook must be a non-empty 2D array, got shape {book.shape}")
    descriptors = extract_patch_descriptors(image, patch_size, stride)
    if descriptors.shape[1] != book.shape[1]:
        raise ValueError(
            f"descriptor dim {descriptors.shape[1]} != codebook dim {book.shape[1]}; "
            "use the same patch_size as when building the codebook")
    dists = ((descriptors[:, None, :] - book[None]) ** 2).sum(axis=2)
    words = np.argmin(dists, axis=1)
    hist = np.bincount(words, minlength=book.shape[0]).astype(np.float64)
    return hist / hist.sum()


def chi_square_distance(hist_a, hist_b):
    """Chi-square distance between two histograms (0 = identical)."""
    a = np.asarray(hist_a, dtype=np.float64)
    b = np.asarray(hist_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(f"histograms must be non-empty 1D arrays of equal shape, got {a.shape} and {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("histograms must contain only finite values")
    if (a < 0).any() or (b < 0).any():
        raise ValueError("histograms must be non-negative")
    denom = a + b
    mask = denom > 0
    return float(0.5 * np.sum((a[mask] - b[mask]) ** 2 / denom[mask]))


class BoVWClassifier:
    """Nearest-neighbour BoVW classifier (chi-square distance)."""

    def __init__(self, k=16, patch_size=8, stride=None, seed=0):
        self.k = _check_int("k", k, 1)
        self.patch_size = _check_int("patch_size", patch_size, 2)
        self.stride = stride
        self.seed = seed
        self.codebook_ = None
        self.histograms_ = None
        self.labels_ = None

    def fit(self, images, labels):
        if not isinstance(images, (list, tuple)) or len(images) == 0:
            raise ValueError("images must be a non-empty list of images")
        labels = list(labels)
        if len(labels) != len(images):
            raise ValueError(f"got {len(images)} images but {len(labels)} labels")
        self.codebook_ = build_codebook(images, self.k, self.patch_size,
                                        self.stride, self.seed)
        self.histograms_ = np.array([encode_histogram(im, self.codebook_,
                                                      self.patch_size, self.stride)
                                     for im in images])
        self.labels_ = labels
        return self

    def predict_one(self, image):
        if self.codebook_ is None:
            raise ValueError("classifier is not fitted yet; call fit() first")
        hist = encode_histogram(image, self.codebook_, self.patch_size, self.stride)
        distances = [chi_square_distance(hist, h) for h in self.histograms_]
        return self.labels_[int(np.argmin(distances))]

    def predict(self, images):
        if not isinstance(images, (list, tuple)) or len(images) == 0:
            raise ValueError("images must be a non-empty list of images")
        return [self.predict_one(im) for im in images]

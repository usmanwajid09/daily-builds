"""Fruit ripeness classification from colour features + kNN.

Features per fruit image: mean hue, mean saturation and the
green/red channel ratio. A small hand-built training set of feature
vectors is classified with k-nearest neighbours (implemented by
hand, no sklearn). Classes: unripe / ripe / overripe. Pure numpy.
"""
import numpy as np

CLASSES = ("unripe", "ripe", "overripe")

# Hand-built training set: (mean hue in degrees, mean saturation,
# green/red ratio) -> class. Hue ~110 = green, ~0 = red, ~35 = brown.
DEFAULT_TRAIN_FEATURES = np.array([
    [115.0, 0.55, 1.45],
    [108.0, 0.48, 1.30],
    [122.0, 0.60, 1.60],
    [100.0, 0.42, 1.20],
    [118.0, 0.52, 1.38],
    [5.0, 0.75, 0.35],
    [12.0, 0.70, 0.45],
    [355.0, 0.80, 0.30],
    [8.0, 0.65, 0.40],
    [2.0, 0.72, 0.38],
    [35.0, 0.45, 0.70],
    [28.0, 0.38, 0.62],
    [42.0, 0.50, 0.78],
    [30.0, 0.35, 0.66],
    [38.0, 0.42, 0.72],
], dtype=float)
DEFAULT_TRAIN_LABELS = np.array(
    ["unripe"] * 5 + ["ripe"] * 5 + ["overripe"] * 5)


def rgb_to_hsv(image):
    """Vectorised RGB (uint8 HxWx3) -> hue degrees, saturation (both arrays)."""
    rgb = np.asarray(image, dtype=float) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    hue = np.zeros_like(maxc)
    nonzero = delta > 1e-9
    r_is_max = nonzero & (maxc == r)
    g_is_max = nonzero & (maxc == g)
    b_is_max = nonzero & (maxc == b)
    hue[r_is_max] = (60.0 * ((g[r_is_max] - b[r_is_max]) / delta[r_is_max])) % 360.0
    hue[g_is_max] = 60.0 * ((b[g_is_max] - r[g_is_max]) / delta[g_is_max]) + 120.0
    hue[b_is_max] = 60.0 * ((r[b_is_max] - g[b_is_max]) / delta[b_is_max]) + 240.0
    saturation = np.where(maxc > 1e-9, delta / np.maximum(maxc, 1e-9), 0.0)
    return hue, saturation


def extract_features(image):
    """Return [mean hue, mean saturation, green/red ratio] for an image.

    Hue is averaged on the unit circle so red hues near 0/360 do not
    cancel out.
    """
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("image must be an HxWx3 array, got shape %s"
                         % (arr.shape,))
    if arr.size == 0:
        raise ValueError("image must not be empty")
    hue, saturation = rgb_to_hsv(arr)
    radians = np.deg2rad(hue)
    mean_hue = float(np.rad2deg(np.arctan2(np.sin(radians).mean(),
                                           np.cos(radians).mean())) % 360.0)
    mean_sat = float(saturation.mean())
    rgb = arr.astype(float)
    green_red = float(rgb[:, :, 1].mean() / max(rgb[:, :, 0].mean(), 1e-6))
    return np.array([mean_hue, mean_sat, green_red], dtype=float)


class FruitRipenessClassifier:
    """kNN classifier over colour features. Classes: unripe/ripe/overripe."""

    def __init__(self, k=3):
        if not isinstance(k, int) or k <= 0:
            raise ValueError("k must be a positive integer")
        self.k = k
        self._fitted = False

    def fit(self, features, labels):
        """Train on an (n, 3) feature array and matching label list."""
        features = np.asarray(features, dtype=float)
        labels = list(labels)
        if features.ndim != 2 or features.shape[1] != 3:
            raise ValueError("features must be an (n, 3) array, got shape %s"
                             % (features.shape,))
        if len(features) != len(labels) or len(labels) == 0:
            raise ValueError("features and labels must be non-empty and the "
                             "same length")
        for label in labels:
            if label not in CLASSES:
                raise ValueError("labels must be one of %s, got %r"
                                 % (CLASSES, label))
        if self.k > len(labels):
            raise ValueError("k=%d is larger than the training set (%d)"
                             % (self.k, len(labels)))
        self.train_features_ = features
        self.train_labels_ = np.array(labels)
        self.mean_ = features.mean(axis=0)
        self.std_ = features.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        self._fitted = True
        return self

    @classmethod
    def with_default_data(cls, k=3):
        """Classifier pre-trained on the built-in colour-feature set."""
        clf = cls(k=k)
        clf.fit(DEFAULT_TRAIN_FEATURES, list(DEFAULT_TRAIN_LABELS))
        return clf

    def _require_fitted(self):
        if not self._fitted:
            raise ValueError("classifier is not fitted yet — call fit() first")

    def _standardize(self, features):
        return (np.asarray(features, dtype=float) - self.mean_) / self.std_

    def predict_features(self, features):
        """Classify a single [mean hue, mean saturation, green/red] vector."""
        self._require_fitted()
        vec = np.asarray(features, dtype=float)
        if vec.shape != (3,):
            raise ValueError("features must be a length-3 vector, got shape %s"
                             % (vec.shape,))
        scaled = self._standardize(vec)
        train_scaled = self._standardize(self.train_features_)
        distances = np.sqrt(((train_scaled - scaled) ** 2).sum(axis=1))
        nearest = np.argsort(distances)[:self.k]
        votes = {}
        for idx in nearest:
            label = self.train_labels_[idx]
            votes[label] = votes.get(label, 0) + 1
        # Majority vote; ties broken by the single nearest neighbour.
        best = max(votes.items(), key=lambda kv: (kv[1], -distances[
            np.where(self.train_labels_ == kv[0])[0]].min()))
        label = best[0]
        confidence = votes[label] / float(self.k)
        return {
            "label": label,
            "confidence": round(float(confidence), 4),
            "features": [round(float(v), 4) for v in vec],
            "nearest_distances": [round(float(distances[i]), 4)
                                  for i in nearest],
        }

    def predict(self, image):
        """Classify a fruit image (HxWx3 uint8 array)."""
        return self.predict_features(extract_features(image))

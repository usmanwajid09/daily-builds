"""Weighted soft-voting ensemble with validation weight search.

Three deliberately different base classifiers -- nearest centroid
(softmax over negative distances), Gaussian naive Bayes, and k-NN
(neighbour vote fractions) -- each output class probabilities; the
ensemble averages them with weights, so a stronger or better
calibrated member can count for more.  Weights can be given directly
or chosen by grid search over the weight simplex on a validation set
(best accuracy, log loss breaks ties), which usually beats equal
weights when one member is weak on the problem at hand.  Features are
standardised once, using training statistics, for all members.
"""
import itertools

import numpy as np


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


class SoftVotingWeights:
    """Weighted soft voting of centroid + Gaussian NB + k-NN.

    Parameters
    ----------
    weights : sequence of 3 non-negative floats or None
        Weights for (centroid, gaussian_nb, knn); normalised to sum 1.
        ``None`` means equal weights.
    knn_k : int   Neighbours for the k-NN member (>= 1).
    temperature : float  Centroid softmax temperature (> 0).
    var_smoothing : float  Added to Gaussian NB variances (> 0).

    Attributes
    ----------
    classes_, weights_ (normalised, possibly searched),
    member_names_, validation_scores_ (after a weight search)
    """

    member_names_ = ("centroid", "gaussian_nb", "knn")

    def __init__(self, weights=None, knn_k=5, temperature=1.0,
                 var_smoothing=1e-9):
        if weights is not None:
            weights = self._validate_weights(weights)
        if knn_k < 1:
            raise ValueError("knn_k must be >= 1")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        if var_smoothing <= 0:
            raise ValueError("var_smoothing must be > 0")
        self.weights = weights
        self.knn_k = int(knn_k)
        self.temperature = float(temperature)
        self.var_smoothing = float(var_smoothing)

    @staticmethod
    def _validate_weights(weights):
        w = np.asarray(weights, dtype=float)
        if w.shape != (3,):
            raise ValueError(
                f"weights must have 3 values (centroid, gaussian_nb, knn), "
                f"got shape {w.shape}")
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must be finite and non-negative")
        if w.sum() <= 0:
            raise ValueError("weights must not all be zero")
        return w / w.sum()

    def fit(self, X, y, X_val=None, y_val=None, search_weights=False):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("y must contain at least two classes")
        if self.knn_k > len(X):
            raise ValueError(
                f"knn_k={self.knn_k} exceeds n_samples={len(X)}")
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0)
        scale = X.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        Xs = (X - self.mean_) / self.scale_
        self._train_X, self._train_y = Xs, y
        self.centroids_ = np.array(
            [Xs[y == c].mean(axis=0) for c in self.classes_])
        self.gnb_mean_ = self.centroids_.copy()
        self.gnb_var_ = np.array(
            [Xs[y == c].var(axis=0) for c in self.classes_]) \
            + self.var_smoothing
        counts = np.array([np.sum(y == c) for c in self.classes_], float)
        self.class_log_prior_ = np.log(counts / counts.sum())
        self.weights_ = (np.full(3, 1.0 / 3.0) if self.weights is None
                         else self.weights.copy())
        self.validation_scores_ = []
        if search_weights:
            if X_val is None or y_val is None:
                raise ValueError(
                    "search_weights=True needs X_val and y_val")
            self.search_weights(X_val, y_val)
        elif X_val is not None or y_val is not None:
            raise ValueError(
                "pass search_weights=True to use X_val/y_val, "
                "or omit them")
        return self

    def _check(self, X):
        if not hasattr(self, "centroids_"):
            raise ValueError("SoftVotingWeights is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return (X - self.mean_) / self.scale_

    def member_probas(self, X):
        """List of 3 (n, n_classes) probability arrays, one per member."""
        Xs = self._check(X)
        diff = Xs[:, None, :] - self.centroids_[None, :, :]
        centroid = _softmax(-np.sqrt(np.sum(diff ** 2, axis=2))
                            / self.temperature)
        gnb_ll = (-0.5 * np.sum(
            np.log(2.0 * np.pi * self.gnb_var_)[None, :, :]
            + diff ** 2 / self.gnb_var_[None, :, :], axis=2)
            + self.class_log_prior_[None, :])
        gaussian_nb = _softmax(gnb_ll)
        dists = np.sqrt(np.sum(
            (Xs[:, None, :] - self._train_X[None, :, :]) ** 2, axis=2))
        neighbours = np.argsort(dists, axis=1)[:, :self.knn_k]
        knn = np.zeros((len(Xs), len(self.classes_)))
        class_index = {c: i for i, c in enumerate(self.classes_)}
        neighbour_classes = np.array(
            [[class_index[c] for c in row]
             for row in self._train_y[neighbours]])
        for i in range(len(Xs)):
            knn[i] = np.bincount(neighbour_classes[i],
                                 minlength=len(self.classes_)) / self.knn_k
        return [centroid, gaussian_nb, knn]

    def _combine(self, member_probas, weights):
        total = sum(w * p for w, p in zip(weights, member_probas))
        return total / total.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        return self._combine(self.member_probas(X), self.weights_)

    def predict(self, X):
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]

    def score(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        if y.ndim != 1 or len(y) != len(pred):
            raise ValueError("y must be 1D with one label per row of X")
        return float(np.mean(pred == y))

    def search_weights(self, X_val, y_val, step=0.25):
        """Grid-search simplex weights on validation data; sets weights_.

        Candidates are all triples of multiples of ``step`` summing to
        1.  Best validation accuracy wins, log loss breaks ties.
        Returns the chosen weights.
        """
        if not hasattr(self, "centroids_"):
            raise ValueError("SoftVotingWeights is not fitted yet; call fit first")
        if not 0 < step <= 1 or abs(round(1.0 / step) * step - 1.0) > 1e-9:
            raise ValueError("step must divide 1 evenly, e.g. 0.25 or 0.1")
        y_val = np.asarray(y_val)
        members = self.member_probas(X_val)
        if y_val.ndim != 1 or len(y_val) != len(members[0]):
            raise ValueError("y_val must be 1D with one label per row of X_val")
        if not np.all(np.isin(y_val, self.classes_)):
            raise ValueError("y_val contains labels not seen during fit")
        units = int(round(1.0 / step))
        candidates = [np.array([a, b, units - a - b], float) / units
                      for a, b in itertools.product(range(units + 1),
                                                    repeat=2)
                      if a + b <= units]
        y_idx = np.array([list(self.classes_).index(c) for c in y_val])
        self.validation_scores_ = []
        best = None
        for w in candidates:
            proba = self._combine(members, w)
            accuracy = float(np.mean(np.argmax(proba, axis=1) == y_idx))
            logloss = float(-np.mean(np.log(np.maximum(
                proba[np.arange(len(y_idx)), y_idx], 1e-15))))
            self.validation_scores_.append(
                {"weights": w.copy(), "accuracy": accuracy,
                 "log_loss": logloss})
            key = (accuracy, -logloss)
            if best is None or key > best[0]:
                best = (key, w)
        self.weights_ = best[1].copy()
        return self.weights_

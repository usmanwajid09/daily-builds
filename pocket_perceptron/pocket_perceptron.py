"""Pocket algorithm: a perceptron that survives non-separable data.

The plain perceptron only converges when the classes are linearly
separable; on overlapping data its weights bounce around forever and
the final weights can be arbitrarily bad.  Gallant's pocket algorithm
(1990) fixes this by keeping a copy of the best-so-far weights "in
the pocket": after every update the current weights are scored on the
full training set, and they replace the pocket copy only when they
classify strictly more examples correctly.  The pocket weights are
therefore never worse than any weights visited during training --
including the final plain-perceptron weights.

Labels may be any two distinct values (``0/1``, ``-1/+1``, strings);
they are mapped internally to ``-1/+1`` and ``predict`` returns the
original labels.  Training is deterministic in dataset order unless
``shuffle=True``.
"""

import math

import numpy as np

__all__ = ["PocketPerceptron"]


def _validate_hyperparams(learning_rate, max_epochs, shuffle, random_state):
    if isinstance(learning_rate, bool) \
            or not isinstance(learning_rate, (int, float)) \
            or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError(
            f"learning_rate must be a positive number, got {learning_rate!r}")
    if not isinstance(max_epochs, int) or isinstance(max_epochs, bool) \
            or max_epochs < 1:
        raise ValueError("max_epochs must be a positive integer")
    if not isinstance(shuffle, bool):
        raise ValueError("shuffle must be a bool")
    if random_state is not None and (
            not isinstance(random_state, int)
            or isinstance(random_state, bool) or random_state < 0):
        raise ValueError("random_state must be None or a non-negative int")


def _validate_X(X, n_features=None):
    if X is None or isinstance(X, (str, bytes)):
        raise ValueError("X must be a 2-D numeric array of shape "
                         "(n_samples, n_features)")
    try:
        raw = np.asarray(X)
    except (ValueError, TypeError):
        raise ValueError("X must be a 2-D numeric array") from None
    if raw.dtype == object or raw.dtype.kind not in "fiu":
        raise ValueError("X must contain real numbers")
    if raw.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {raw.shape}")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if n_features is not None and raw.shape[1] != n_features:
        raise ValueError(
            f"X has {raw.shape[1]} features, expected {n_features}")
    data = raw.astype(np.float64)
    if not np.isfinite(data).all():
        raise ValueError("X values must be finite (no NaN or inf)")
    return data


class PocketPerceptron:
    """Binary perceptron with pocket (best-so-far) weights.

    Parameters
    ----------
    learning_rate : float, default 1.0
        Step size multiplier on each mistake.
    max_epochs : int, default 1000
        Passes over the data; training stops early once an epoch makes
        no mistakes (separable data).
    shuffle : bool, default False
        Shuffle sample order each epoch (seeded by ``random_state``).
    random_state : int or None
        Seed for shuffling; ignored when ``shuffle`` is False.

    Attributes after ``fit``: ``coef_`` / ``intercept_`` (pocket
    weights), ``final_coef_`` / ``final_intercept_`` (where the plain
    perceptron ended up), ``pocket_score_`` (training accuracy of the
    pocket weights), ``classes_``, ``n_iter_`` (epochs run),
    ``history_`` (pocket score after each epoch).
    """

    def __init__(self, learning_rate=1.0, max_epochs=1000, shuffle=False,
                 random_state=None):
        _validate_hyperparams(learning_rate, max_epochs, shuffle,
                              random_state)
        self.learning_rate = float(learning_rate)
        self.max_epochs = max_epochs
        self.shuffle = shuffle
        self.random_state = random_state
        self._fitted = False

    # -- internal helpers -------------------------------------------------
    @staticmethod
    def _accuracy(weights, bias, X, y_signed):
        predictions = np.where(X @ weights + bias >= 0, 1, -1)
        return float(np.mean(predictions == y_signed))

    def _check_fitted(self):
        if not self._fitted:
            raise ValueError("PocketPerceptron is not fitted yet; "
                             "call fit(X, y) first")

    # -- public API -------------------------------------------------------
    def fit(self, X, y):
        """Train on ``X`` (n x d) with binary labels ``y``; returns self."""
        data = _validate_X(X)
        if y is None or isinstance(y, (str, bytes)):
            raise ValueError("y must be a 1-D sequence of binary labels")
        try:
            labels = np.asarray(y)
        except (ValueError, TypeError):
            raise ValueError("y must be a 1-D sequence of binary labels") \
                from None
        if labels.ndim != 1:
            raise ValueError(f"y must be 1-D, got shape {labels.shape}")
        if len(labels) != len(data):
            raise ValueError(
                f"X has {len(data)} samples but y has {len(labels)} labels")
        if len(data) < 2:
            raise ValueError("need at least 2 samples to train")
        try:
            classes = np.unique(labels)
        except TypeError:
            raise ValueError("y labels must be comparable values") from None
        if len(classes) != 2:
            raise ValueError(
                f"y must contain exactly 2 classes, got {len(classes)}: "
                f"{list(classes)!r}")
        y_signed = np.where(labels == classes[1], 1.0, -1.0)

        rng = np.random.default_rng(self.random_state)
        weights = np.zeros(data.shape[1])
        bias = 0.0
        # The pocket starts with the initial weights, so it can never
        # end up worse than doing nothing.
        pocket_weights = weights.copy()
        pocket_bias = bias
        pocket_score = self._accuracy(weights, bias, data, y_signed)
        history = []
        epochs_run = 0

        for epoch in range(self.max_epochs):
            epochs_run = epoch + 1
            order = rng.permutation(len(data)) if self.shuffle \
                else np.arange(len(data))
            mistakes = 0
            for idx in order:
                if y_signed[idx] * (data[idx] @ weights + bias) <= 0:
                    step = self.learning_rate * y_signed[idx]
                    weights = weights + step * data[idx]
                    bias += step
                    mistakes += 1
                    score = self._accuracy(weights, bias, data, y_signed)
                    if score > pocket_score:
                        pocket_score = score
                        pocket_weights = weights.copy()
                        pocket_bias = bias
            history.append(pocket_score)
            if mistakes == 0:
                break

        self.classes_ = classes
        self.coef_ = pocket_weights
        self.intercept_ = float(pocket_bias)
        self.final_coef_ = weights
        self.final_intercept_ = float(bias)
        self.pocket_score_ = float(pocket_score)
        self.n_features_in_ = data.shape[1]
        self.n_iter_ = epochs_run
        self.history_ = history
        self._fitted = True
        return self

    def decision_function(self, X):
        """Signed distance-like scores ``X @ coef_ + intercept_``."""
        self._check_fitted()
        data = _validate_X(X, n_features=self.n_features_in_)
        return data @ self.coef_ + self.intercept_

    def predict(self, X):
        """Predicted labels, in the original label values seen by fit."""
        scores = self.decision_function(X)
        return np.where(scores >= 0, self.classes_[1], self.classes_[0])

    def score(self, X, y):
        """Accuracy of the pocket weights on ``(X, y)``, in ``[0, 1]``."""
        self._check_fitted()
        predictions = self.predict(X)
        if y is None or isinstance(y, (str, bytes)):
            raise ValueError("y must be a 1-D sequence of labels")
        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != len(predictions):
            raise ValueError(
                f"y must be 1-D with {len(predictions)} labels, "
                f"got shape {labels.shape}")
        return float(np.mean(predictions == labels))

"""Extreme Learning Machine (ELM) classifier, implemented with numpy only.

An ELM is a single-hidden-layer feedforward network whose hidden-layer
weights are drawn at random and never trained. Only the output weights
are learned, by ridge regression from the hidden activations to the
one-hot class labels. Because the readout is a closed-form linear
solve, training is a single matrix inversion — no backpropagation,
no epochs — yet the random tanh features make well-separated classes
linearly separable in hidden space.

Classes: any hashable labels (stored in ``classes_``); multiclass via
one-hot targets and argmax over the readout scores.
"""
import numpy as np

_ACTIVATIONS = ("tanh", "sigmoid", "relu")


def _activate(name, z):
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))
    return np.maximum(z, 0.0)  # relu


def make_blobs(n_per_class=100, centers=None, std=0.8, seed=0):
    """Generate synthetic 2-D blobs: well-separated Gaussian clusters.

    Returns (X, y) with X shape (n_classes * n_per_class, 2) and integer
    labels 0..n_classes-1. Default centres form a triangle so a linear
    readout on random tanh features separates them easily.
    """
    if centers is None:
        centers = [(-3.0, -3.0), (3.0, -3.0), (0.0, 3.5)]
    if n_per_class <= 0:
        raise ValueError("n_per_class must be a positive integer, got %r"
                         % (n_per_class,))
    if std <= 0:
        raise ValueError("std must be positive, got %r" % (std,))
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for label, centre in enumerate(centers):
        xs.append(rng.normal(loc=centre, scale=std,
                             size=(n_per_class, 2)))
        ys.append(np.full(n_per_class, label, dtype=int))
    return np.vstack(xs), np.concatenate(ys)


class ELMClassifier:
    """Extreme Learning Machine classifier.

    Parameters
    ----------
    n_hidden : int
        Number of random hidden units (default 100).
    alpha : float
        Ridge penalty on the output weights (default 1.0). Larger
        alpha shrinks the readout towards zero.
    activation : str
        Hidden activation: "tanh" (default), "sigmoid" or "relu".
    random_state : int or None
        Seed for the random hidden weights, for reproducibility.
    """

    def __init__(self, n_hidden=100, alpha=1.0, activation="tanh",
                 random_state=None):
        if not isinstance(n_hidden, (int, np.integer)) or n_hidden <= 0:
            raise ValueError("n_hidden must be a positive integer, got %r"
                             % (n_hidden,))
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be a finite number >= 0, got %r"
                             % (alpha,))
        if activation not in _ACTIVATIONS:
            raise ValueError("activation must be one of %s, got %r"
                             % (_ACTIVATIONS, activation))
        if random_state is not None and not isinstance(
                random_state, (int, np.integer)):
            raise ValueError("random_state must be an int or None, got %r"
                             % (random_state,))
        self.n_hidden = int(n_hidden)
        self.alpha = float(alpha)
        self.activation = activation
        self.random_state = random_state
        self._fitted = False

    def fit(self, X, y):
        """Fit the ridge readout on random hidden features of X."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array, got shape %s"
                             % (X.shape,))
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty, got shape %s"
                             % (X.shape,))
        if y.ndim != 1:
            raise ValueError("y must be a 1-D array, got shape %s"
                             % (y.shape,))
        if len(y) != X.shape[0]:
            raise ValueError("X and y must have the same number of samples, "
                             "got %d and %d" % (X.shape[0], len(y)))
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("need at least 2 classes to fit, got %d"
                             % len(self.classes_))
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0

        rng = np.random.default_rng(self.random_state)
        scale = 1.0 / np.sqrt(X.shape[1])
        self.W_ = rng.normal(0.0, scale, size=(X.shape[1], self.n_hidden))
        self.b_ = rng.uniform(-1.0, 1.0, size=self.n_hidden)

        H = self._hidden(X)
        # One-hot targets, shape (n_samples, n_classes).
        Y = np.zeros((X.shape[0], len(self.classes_)))
        for j, c in enumerate(self.classes_):
            Y[y == c, j] = 1.0
        # Ridge solve: beta = (H^T H + alpha I)^-1 H^T Y.
        A = H.T @ H + self.alpha * np.eye(self.n_hidden)
        self.beta_ = np.linalg.solve(A, H.T @ Y)
        self._fitted = True
        return self

    def _require_fitted(self):
        if not self._fitted:
            raise ValueError("classifier is not fitted yet — call fit() first")

    def _hidden(self, X):
        X = np.asarray(X, dtype=float)
        X_std = (X - self.mean_) / self.std_
        return _activate(self.activation, X_std @ self.W_ + self.b_)

    def _check_X(self, X):
        self._require_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array, got shape %s"
                             % (X.shape,))
        if X.shape[0] == 0:
            raise ValueError("X must not be empty")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has %d features but the model was fitted "
                             "with %d" % (X.shape[1], self.n_features_in_))
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        return X

    def decision_scores(self, X):
        """Raw readout scores, shape (n_samples, n_classes)."""
        X = self._check_X(X)
        return self._hidden(X) @ self.beta_

    def predict(self, X):
        """Predicted class label for each row of X."""
        scores = self.decision_scores(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        """Class probabilities via softmax over the readout scores."""
        scores = self.decision_scores(X)
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    def score(self, X, y):
        """Mean accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

"""Kernel perceptron classifier (dual form).

Keeps a dual coefficient per training point and updates it only on
mistakes, so the decision function is a kernel expansion over the
support points.  Kernels: ``linear``, ``rbf`` and ``poly``.  Features
are standardised internally (important for RBF).  Multiclass is
one-vs-rest.  On separable data the mistake count reaches zero.
"""
import numpy as np

_KERNELS = ("linear", "rbf", "poly")


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


class KernelPerceptron:
    def __init__(self, kernel="rbf", gamma=None, degree=3, coef0=1.0,
                 eta0=1.0, max_iter=100, shuffle=True, random_state=0):
        if kernel not in _KERNELS:
            raise ValueError(f"kernel must be one of {_KERNELS}, got {kernel!r}")
        if gamma is not None and gamma <= 0:
            raise ValueError("gamma must be positive or None")
        if int(degree) < 1:
            raise ValueError("degree must be >= 1")
        if eta0 <= 0:
            raise ValueError("eta0 must be positive")
        if int(max_iter) < 1:
            raise ValueError("max_iter (epochs) must be >= 1")
        self.kernel, self.gamma = kernel, gamma
        self.degree, self.coef0 = int(degree), float(coef0)
        self.eta0, self.max_iter = float(eta0), int(max_iter)
        self.shuffle, self.random_state = bool(shuffle), random_state

    def _kernel(self, A, B):
        if self.kernel == "linear":
            return A @ B.T
        if self.kernel == "poly":
            return (self.gamma_ * (A @ B.T) + self.coef0) ** self.degree
        sq = (np.sum(A ** 2, axis=1)[:, None] + np.sum(B ** 2, axis=1)[None, :]
              - 2.0 * (A @ B.T))
        return np.exp(-self.gamma_ * np.maximum(sq, 0.0))

    def fit(self, X, y):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("need at least 2 classes to train a classifier")
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        self.X_train_ = Xs
        self.gamma_ = (1.0 / X.shape[1]) if self.gamma is None else float(self.gamma)
        K = self._kernel(Xs, Xs)
        targets = classes[1:] if len(classes) == 2 else classes
        signed = np.array([[1.0 if yi == c else -1.0 for yi in y]
                           for c in targets])          # (n_targets, n)
        alpha = np.zeros((len(targets), len(X)))
        bias = np.zeros(len(targets))
        rng = np.random.default_rng(self.random_state)
        self.mistakes_history_ = []
        for _ in range(self.max_iter):
            order = rng.permutation(len(X)) if self.shuffle else np.arange(len(X))
            mistakes = 0
            for i in order:
                scores = K[i] @ alpha.T + bias
                wrong = signed[:, i] * scores <= 0
                if np.any(wrong):
                    mistakes += int(np.sum(wrong))
                    alpha[wrong, i] += self.eta0 * signed[wrong, i]
                    bias[wrong] += self.eta0 * signed[wrong, i]
            self.mistakes_history_.append(mistakes)
            if mistakes == 0:
                break
        self.dual_coef_ = alpha
        self.intercept_ = bias
        self.support_ = np.where(np.any(alpha != 0, axis=0))[0]
        self.n_iter_ = len(self.mistakes_history_)
        return self

    def decision_function(self, X):
        if not hasattr(self, "dual_coef_"):
            raise ValueError(
                "KernelPerceptron is not fitted yet; call fit(X, y) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        Xs = (X - self.mean_) / self.scale_
        scores = self._kernel(Xs, self.X_train_) @ self.dual_coef_.T + self.intercept_
        return scores[:, 0] if len(self.classes_) == 2 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if len(self.classes_) == 2:
            return np.where(scores >= 0, self.classes_[1], self.classes_[0])
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X, y):
        y = np.asarray(y)
        if len(y) == 0:
            raise ValueError("y must not be empty")
        return float(np.mean(self.predict(X) == y))

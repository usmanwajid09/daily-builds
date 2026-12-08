"""Linear classifier trained with the modified Huber loss via SGD.

For margin m = y*f(x), y in {-1,+1}:
    loss = 0            if m >= 1
           (1-m)^2      if -1 <= m < 1
           -4m          if m < -1
It is smooth near the margin (unlike hinge) and linear for badly
misclassified points, so outliers do not dominate (unlike squared loss).
Multiclass is handled one-vs-rest. Features are standardised internally.
"""
import numpy as np


def modified_huber_loss(margin):
    """Element-wise modified Huber loss for an array/scalar of margins."""
    m = np.asarray(margin, dtype=float)
    return np.where(m >= 1.0, 0.0, np.where(m >= -1.0, (1.0 - m) ** 2, -4.0 * m))


def _loss_grad_wrt_score(margin, y_signed):
    """d loss / d f where margin = y_signed * f."""
    m = np.asarray(margin, dtype=float)
    return np.where(m >= 1.0, 0.0,
                    np.where(m >= -1.0, -2.0 * y_signed * (1.0 - m), -4.0 * y_signed))


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


class HuberClassifier:
    def __init__(self, learning_rate=0.05, n_epochs=300, alpha=1e-4,
                 shuffle=True, random_state=0):
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if int(n_epochs) < 1:
            raise ValueError("n_epochs must be >= 1")
        if alpha < 0:
            raise ValueError("alpha (L2 strength) must be >= 0")
        self.learning_rate = float(learning_rate)
        self.n_epochs = int(n_epochs)
        self.alpha = float(alpha)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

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
        # Binary: one weight vector for classes_[1]; multiclass: OvR rows.
        targets = classes[1:] if len(classes) == 2 else classes
        rng = np.random.default_rng(self.random_state)
        W = np.zeros((len(targets), X.shape[1]))
        b = np.zeros(len(targets))
        self.loss_history_ = []
        for epoch in range(self.n_epochs):
            order = rng.permutation(len(X)) if self.shuffle else np.arange(len(X))
            lr = self.learning_rate / (1.0 + 0.01 * epoch)
            for i in order:
                for k, cls in enumerate(targets):
                    ys = 1.0 if y[i] == cls else -1.0
                    f = Xs[i] @ W[k] + b[k]
                    g = _loss_grad_wrt_score(ys * f, ys)
                    W[k] -= lr * (g * Xs[i] + self.alpha * W[k])
                    b[k] -= lr * g
            scores = Xs @ W.T + b
            losses = [modified_huber_loss(np.where(y == c, 1.0, -1.0) * scores[:, k]).mean()
                      for k, c in enumerate(targets)]
            self.loss_history_.append(float(np.mean(losses)))
        self.coef_ = W
        self.intercept_ = b
        self.n_iter_ = self.n_epochs
        return self

    def decision_function(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("HuberClassifier is not fitted yet; call fit(X, y) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        scores = ((X - self.mean_) / self.scale_) @ self.coef_.T + self.intercept_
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

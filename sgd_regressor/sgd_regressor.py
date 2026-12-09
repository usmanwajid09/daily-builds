"""Linear regression by stochastic gradient descent.

Squared or Huber loss, L2 penalty (``alpha``), and three learning-rate
schedules: ``constant``, ``invscaling`` (eta0 / (1 + decay*t)**power_t)
and ``optimal``-style 1/(alpha*(t+t0)) decay.  Features are standardised
internally; coefficients are reported on the original scale.  Optional
early stopping halts when the epoch loss stops improving by ``tol`` for
``n_iter_no_change`` consecutive epochs.
"""
import numpy as np

_SCHEDULES = ("constant", "invscaling", "optimal")
_LOSSES = ("squared", "huber")


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _validate_y(y, n):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("y must be 1D with one value per row of X")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite values")
    return y


class SGDRegressor:
    def __init__(self, loss="squared", alpha=1e-4, eta0=0.01,
                 learning_rate="invscaling", decay=0.01, power_t=0.5,
                 huber_delta=1.0, max_iter=200, shuffle=True,
                 early_stopping=False, tol=1e-6, n_iter_no_change=10,
                 random_state=0):
        if loss not in _LOSSES:
            raise ValueError(f"loss must be one of {_LOSSES}, got {loss!r}")
        if learning_rate not in _SCHEDULES:
            raise ValueError(
                f"learning_rate must be one of {_SCHEDULES}, got {learning_rate!r}")
        if alpha < 0:
            raise ValueError("alpha (L2 strength) must be >= 0")
        if eta0 <= 0:
            raise ValueError("eta0 must be positive")
        if decay < 0:
            raise ValueError("decay must be >= 0")
        if huber_delta <= 0:
            raise ValueError("huber_delta must be positive")
        if int(max_iter) < 1:
            raise ValueError("max_iter (epochs) must be >= 1")
        if tol < 0:
            raise ValueError("tol must be >= 0")
        if int(n_iter_no_change) < 1:
            raise ValueError("n_iter_no_change must be >= 1")
        self.loss, self.alpha, self.eta0 = loss, float(alpha), float(eta0)
        self.learning_rate, self.decay = learning_rate, float(decay)
        self.power_t, self.huber_delta = float(power_t), float(huber_delta)
        self.max_iter, self.shuffle = int(max_iter), bool(shuffle)
        self.early_stopping, self.tol = bool(early_stopping), float(tol)
        self.n_iter_no_change = int(n_iter_no_change)
        self.random_state = random_state

    def _eta(self, t):
        if self.learning_rate == "constant":
            return self.eta0
        if self.learning_rate == "invscaling":
            return self.eta0 / (1.0 + self.decay * t) ** self.power_t
        # optimal: 1 / (alpha * (t + t0)) with t0 chosen so eta(0) = eta0
        a = max(self.alpha, 1e-8)
        return 1.0 / (a * (t + 1.0 / (a * self.eta0)))

    def _grad_factor(self, err):
        """d loss / d prediction for one residual err = pred - y."""
        if self.loss == "squared":
            return err
        d = self.huber_delta
        return err if abs(err) <= d else d * np.sign(err)

    def _epoch_loss(self, Xs, y, w, b):
        err = Xs @ w + b - y
        if self.loss == "squared":
            data = 0.5 * np.mean(err ** 2)
        else:
            d = self.huber_delta
            a = np.abs(err)
            data = np.mean(np.where(a <= d, 0.5 * err ** 2,
                                    d * (a - 0.5 * d)))
        return float(data + 0.5 * self.alpha * np.sum(w ** 2))

    def fit(self, X, y):
        X = _validate_X(X)
        y = _validate_y(y, len(X))
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        rng = np.random.default_rng(self.random_state)
        w, b, t = np.zeros(X.shape[1]), float(y.mean()), 0
        self.loss_history_ = []
        best, bad_epochs = np.inf, 0
        for _ in range(self.max_iter):
            order = rng.permutation(len(X)) if self.shuffle else np.arange(len(X))
            for i in order:
                eta = self._eta(t)
                t += 1
                g = self._grad_factor(float(Xs[i] @ w + b - y[i]))
                w -= eta * (g * Xs[i] + self.alpha * w)
                b -= eta * g
            loss = self._epoch_loss(Xs, y, w, b)
            self.loss_history_.append(loss)
            if self.early_stopping:
                if best - loss > self.tol:
                    best, bad_epochs = loss, 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= self.n_iter_no_change:
                        break
        self.n_iter_ = len(self.loss_history_)
        self.coef_ = w / self.scale_
        self.intercept_ = float(b - np.sum(self.mean_ / self.scale_ * w))
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("SGDRegressor is not fitted yet; call fit(X, y) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        y = _validate_y(y, len(np.asarray(X)))
        ss_res = float(np.sum((y - self.predict(X)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            raise ValueError("R^2 is undefined when y is constant")
        return 1.0 - ss_res / ss_tot

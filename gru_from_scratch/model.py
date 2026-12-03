"""GRU (Gated Recurrent Unit) from scratch, with full BPTT + Adam.

A single-layer GRU reads a window of scalar values (e.g. samples of a
sine wave) and predicts the next value. Everything is implemented by
hand in numpy: the GRU cell (update gate, reset gate, candidate state),
backpropagation through time over the whole window, and the Adam
optimizer. No deep-learning framework, no sklearn, no scipy.

GRU cell (per time step, h_prev is the previous hidden state):
    z = sigmoid(x @ Wz + h_prev @ Uz + bz)          # update gate
    r = sigmoid(x @ Wr + h_prev @ Ur + br)          # reset gate
    h~ = tanh(x @ Wh + (r * h_prev) @ Uh + bh)      # candidate state
    h = (1 - z) * h_prev + z * h~                   # new hidden state
Prediction: y = h_last @ Wy + by (a linear read-out from the final
hidden state). Loss is mean squared error.
"""
import numpy as np


def sigmoid(x):
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _sigmoid_deriv(z):
    return z * (1.0 - z)


def _tanh_deriv(h_tilde):
    return 1.0 - h_tilde ** 2


class GRUCell:
    """One GRU cell: parameters, forward step and backward step.

    Parameters are stored as numpy arrays:
      Wz, Wr, Wh : (input_size, hidden_size)   input -> gate weights
      Uz, Ur, Uh : (hidden_size, hidden_size)  hidden -> gate weights
      bz, br, bh : (hidden_size,)               gate biases
    """

    def __init__(self, input_size, hidden_size, rng):
        if not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size must be a positive integer, got %r"
                             % (input_size,))
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer, got %r"
                             % (hidden_size,))
        self.input_size = input_size
        self.hidden_size = hidden_size
        # Xavier-style init: scale 1/sqrt(fan-in) keeps gate pre-activations
        # near zero at the start, so gates begin half-open.
        self.params = {
            "Wz": rng.normal(0, 1.0 / np.sqrt(input_size),
                             (input_size, hidden_size)),
            "Wr": rng.normal(0, 1.0 / np.sqrt(input_size),
                             (input_size, hidden_size)),
            "Wh": rng.normal(0, 1.0 / np.sqrt(input_size),
                             (input_size, hidden_size)),
            "Uz": rng.normal(0, 1.0 / np.sqrt(hidden_size),
                             (hidden_size, hidden_size)),
            "Ur": rng.normal(0, 1.0 / np.sqrt(hidden_size),
                             (hidden_size, hidden_size)),
            "Uh": rng.normal(0, 1.0 / np.sqrt(hidden_size),
                             (hidden_size, hidden_size)),
            "bz": np.zeros(hidden_size),
            "br": np.zeros(hidden_size),
            "bh": np.zeros(hidden_size),
        }

    def forward_step(self, x_t, h_prev):
        """One step. x_t: (batch, input_size), h_prev: (batch, hidden).

        Returns (h, cache) where cache holds everything the backward
        step needs.
        """
        p = self.params
        a_z = x_t @ p["Wz"] + h_prev @ p["Uz"] + p["bz"]
        z = sigmoid(a_z)
        a_r = x_t @ p["Wr"] + h_prev @ p["Ur"] + p["br"]
        r = sigmoid(a_r)
        rh = r * h_prev
        a_h = x_t @ p["Wh"] + rh @ p["Uh"] + p["bh"]
        h_tilde = np.tanh(a_h)
        h = (1.0 - z) * h_prev + z * h_tilde
        cache = {"x_t": x_t, "h_prev": h_prev, "z": z, "r": r,
                 "rh": rh, "h_tilde": h_tilde}
        return h, cache

    def backward_step(self, dh, cache):
        """Backward through one step.

        dh: gradient of the loss wrt this step's hidden state (already
        includes the gradient flowing back from later steps).
        Returns (dh_prev, grads) with dh_prev the gradient wrt h_prev
        and grads a dict of parameter gradients for this step.
        """
        p = self.params
        x_t = cache["x_t"]
        h_prev = cache["h_prev"]
        z = cache["z"]
        r = cache["r"]
        rh = cache["rh"]
        h_tilde = cache["h_tilde"]

        # h = (1 - z) * h_prev + z * h_tilde
        dz = dh * (h_tilde - h_prev)
        dh_tilde = dh * z
        dh_prev = dh * (1.0 - z)

        # h_tilde = tanh(a_h)
        da_h = dh_tilde * _tanh_deriv(h_tilde)
        grads = {
            "Wh": x_t.T @ da_h,
            "Uh": rh.T @ da_h,
            "bh": da_h.sum(axis=0),
        }
        # a_h = x @ Wh + (r * h_prev) @ Uh + bh
        d_rh = da_h @ p["Uh"].T
        dr = d_rh * h_prev
        dh_prev = dh_prev + d_rh * r

        # r = sigmoid(a_r)
        da_r = dr * _sigmoid_deriv(r)
        grads["Wr"] = x_t.T @ da_r
        grads["Ur"] = h_prev.T @ da_r
        grads["br"] = da_r.sum(axis=0)
        dh_prev = dh_prev + da_r @ p["Ur"].T

        # z = sigmoid(a_z)
        da_z = dz * _sigmoid_deriv(z)
        grads["Wz"] = x_t.T @ da_z
        grads["Uz"] = h_prev.T @ da_z
        grads["bz"] = da_z.sum(axis=0)
        dh_prev = dh_prev + da_z @ p["Uz"].T

        return dh_prev, grads


class GRURegressor:
    """Sequence-to-one regression with a from-scratch GRU + Adam.

    fit(X, y) trains on windows X of shape (n, seq_len, input_size)
    with targets y of shape (n,) (the value right after each window).
    predict(X) returns the predicted next value for each window.
    """

    def __init__(self, input_size=1, hidden_size=16, learning_rate=0.01,
                 epochs=300, seed=42):
        if not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size must be a positive integer, got %r"
                             % (input_size,))
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer, got %r"
                             % (hidden_size,))
        if not isinstance(learning_rate, (int, float)) or learning_rate <= 0:
            raise ValueError("learning_rate must be a positive number, got %r"
                             % (learning_rate,))
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer, got %r"
                             % (epochs,))
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.learning_rate = float(learning_rate)
        self.epochs = epochs
        self.seed = seed
        self._fitted = False
        self.history_ = []

    # -- setup ---------------------------------------------------------
    def _init_params(self):
        rng = np.random.default_rng(self.seed)
        self.cell = GRUCell(self.input_size, self.hidden_size, rng)
        self.params = dict(self.cell.params)
        self.params["Wy"] = rng.normal(
            0, 1.0 / np.sqrt(self.hidden_size), (self.hidden_size, 1))
        self.params["by"] = np.zeros(1)
        self.cell.params = self.params  # cell reads/writes the same dict
        # Adam state, one moment pair per parameter.
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_t = 0

    # -- forward -------------------------------------------------------
    def _forward(self, X):
        """Run the GRU over all windows. Returns (y_pred, caches, h_last)."""
        n, seq_len, _ = X.shape
        h = np.zeros((n, self.hidden_size))
        caches = []
        for t in range(seq_len):
            h, cache = self.cell.forward_step(X[:, t, :], h)
            caches.append(cache)
        y_pred = (h @ self.params["Wy"] + self.params["by"]).ravel()
        return y_pred, caches, h

    # -- loss + full BPTT ----------------------------------------------
    def _loss_and_grads(self, X, y):
        """MSE loss and exact gradients wrt every parameter (full BPTT)."""
        n = X.shape[0]
        y_pred, caches, h_last = self._forward(X)
        diff = y_pred - y
        loss = float(np.mean(diff ** 2))

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dy = 2.0 * diff / n
        grads["Wy"] = h_last.T @ dy.reshape(-1, 1)
        grads["by"] = np.array([dy.sum()])
        dh = dy.reshape(-1, 1) @ self.params["Wy"].T
        for t in reversed(range(X.shape[1])):
            dh, step_grads = self.cell.backward_step(dh, caches[t])
            for k, g in step_grads.items():
                grads[k] += g
        return loss, grads

    def _adam_step(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        """One Adam update, with per-parameter gradients clipped to [-5, 5]."""
        self._adam_t += 1
        for k in self.params:
            g = np.clip(grads[k], -5.0, 5.0)
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * g * g
            m_hat = self._m[k] / (1.0 - beta1 ** self._adam_t)
            v_hat = self._v[k] / (1.0 - beta2 ** self._adam_t)
            self.params[k] -= (self.learning_rate * m_hat
                               / (np.sqrt(v_hat) + eps))

    # -- public API ----------------------------------------------------
    def fit(self, X, y, epochs=None, verbose=False):
        """Train on windows X (n, seq_len, input_size), targets y (n,)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 3 or X.shape[2] != self.input_size:
            raise ValueError(
                "X must have shape (n, seq_len, %d), got shape %s"
                % (self.input_size, X.shape))
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be non-empty with seq_len >= 1")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must be a 1-D array of length %d, got shape %s"
                             % (X.shape[0], y.shape))
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values")
        if epochs is not None:
            if not isinstance(epochs, int) or epochs <= 0:
                raise ValueError("epochs must be a positive integer, got %r"
                                 % (epochs,))
        else:
            epochs = self.epochs
        self.seq_len_ = X.shape[1]
        self._init_params()
        self.history_ = []
        for epoch in range(epochs):
            loss, grads = self._loss_and_grads(X, y)
            self._adam_step(grads)
            self.history_.append(loss)
            if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
                print("epoch %d/%d loss %.6f" % (epoch + 1, epochs, loss))
        self._fitted = True
        return self

    def _require_fitted(self):
        if not self._fitted:
            raise ValueError("model is not fitted yet — call fit() first")

    def predict(self, X):
        """Predict the next value for each window in X (n, seq_len, 1)."""
        self._require_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or X.shape[2] != self.input_size:
            raise ValueError(
                "X must have shape (n, seq_len, %d), got shape %s"
                % (self.input_size, X.shape))
        if X.shape[0] == 0:
            raise ValueError("X must be non-empty")
        if X.shape[1] != self.seq_len_:
            raise ValueError("X has seq_len %d but the model was trained on "
                             "seq_len %d" % (X.shape[1], self.seq_len_))
        y_pred, _, _ = self._forward(X)
        return y_pred

    def predict_next(self, window):
        """Predict the next value after a single 1-D window of values."""
        window = np.asarray(window, dtype=float)
        if window.ndim != 1:
            raise ValueError("window must be a 1-D array, got shape %s"
                             % (window.shape,))
        return float(self.predict(window.reshape(1, -1, self.input_size))[0])


def make_sine_data(n_sequences, seq_len, step=0.1, freq=(0.8, 1.2), seed=0):
    """Sine-wave next-step data.

    Each sequence is sin(freq * t + phase) sampled every `step`, with a
    random phase and a random frequency in `freq`. Returns (X, y) where
    X is (n, seq_len, 1) windows and y is the value right after each
    window — the classic next-step prediction task.
    """
    if not isinstance(n_sequences, int) or n_sequences <= 0:
        raise ValueError("n_sequences must be a positive integer, got %r"
                         % (n_sequences,))
    if not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError("seq_len must be a positive integer, got %r"
                         % (seq_len,))
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, n_sequences)
    freqs = rng.uniform(freq[0], freq[1], n_sequences)
    t = np.arange(seq_len + 1) * step
    waves = np.sin(freqs[:, None] * t[None, :] + phases[:, None])
    return waves[:, :-1, None], waves[:, -1]


def persistence_mse(X, y):
    """MSE of the naive baseline: predict the next value = last seen value."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 3 or X.shape[0] == 0:
        raise ValueError("X must be a non-empty (n, seq_len, input_size) "
                         "array, got shape %s" % (X.shape,))
    if y.shape != (X.shape[0],):
        raise ValueError("y must have length %d, got shape %s"
                         % (X.shape[0], y.shape))
    return float(np.mean((X[:, -1, 0] - y) ** 2))


def mean_squared_error(y_true, y_pred):
    """Plain MSE between two 1-D arrays of the same length."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D arrays of the same "
                         "shape, got %s and %s" % (y_true.shape, y_pred.shape))
    if y_true.size == 0:
        raise ValueError("arrays must be non-empty")
    return float(np.mean((y_true - y_pred) ** 2))

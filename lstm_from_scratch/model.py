"""LSTM from scratch (numpy only) with backpropagation through time.

A single-layer LSTM reads a sequence and predicts the next value after
it. Parameters are trained with Adam and gradient clipping. The demo task
is next-step prediction of a sine wave — a genuinely learnable task where
the trained model must clearly beat both the mean predictor and the
"repeat the last value" (persistence) baseline.
"""

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LSTM:
    """One-layer LSTM for sequence-to-one regression."""

    def __init__(self, input_size=1, hidden_size=32, output_size=1, seed=None):
        if not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size must be a positive integer")
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not isinstance(output_size, int) or output_size <= 0:
            raise ValueError("output_size must be a positive integer")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.rng = np.random.default_rng(seed)
        concat = input_size + hidden_size
        scale = np.sqrt(1.0 / concat)
        self.params = {
            "Wf": self.rng.normal(0, scale, (hidden_size, concat)),
            "Wi": self.rng.normal(0, scale, (hidden_size, concat)),
            "Wg": self.rng.normal(0, scale, (hidden_size, concat)),
            "Wo": self.rng.normal(0, scale, (hidden_size, concat)),
            "bf": np.zeros(hidden_size),
            "bi": np.zeros(hidden_size),
            "bg": np.zeros(hidden_size),
            "bo": np.zeros(hidden_size),
            # Forget-gate bias starts at 1 so the cell remembers by default.
            "Wy": self.rng.normal(0, np.sqrt(1.0 / hidden_size),
                                   (output_size, hidden_size)),
            "by": np.zeros(output_size),
        }
        self.params["bf"] = np.ones(hidden_size)
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_t = 0

    # -- forward ---------------------------------------------------------
    def forward(self, X):
        """Run the LSTM over a batch. Returns (y_pred, caches).

        X has shape (batch, seq_len, input_size); y_pred is (batch, output_size).
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or X.shape[2] != self.input_size:
            raise ValueError(
                f"X must have shape (batch, seq_len, {self.input_size})")
        if X.shape[1] == 0:
            raise ValueError("sequences must have at least one step")
        batch, seq_len, _ = X.shape
        h = np.zeros((batch, self.hidden_size))
        c = np.zeros((batch, self.hidden_size))
        caches = []
        p = self.params
        for t in range(seq_len):
            concat = np.concatenate([X[:, t, :], h], axis=1)
            f = _sigmoid(concat @ p["Wf"].T + p["bf"])
            i = _sigmoid(concat @ p["Wi"].T + p["bi"])
            g = np.tanh(concat @ p["Wg"].T + p["bg"])
            o = _sigmoid(concat @ p["Wo"].T + p["bo"])
            c_prev = c
            c = f * c_prev + i * g
            tanh_c = np.tanh(c)
            h = o * tanh_c
            caches.append({"concat": concat, "f": f, "i": i, "g": g, "o": o,
                           "c_prev": c_prev, "c": c, "tanh_c": tanh_c})
        y_pred = h @ p["Wy"].T + p["by"]
        return y_pred, caches

    def predict(self, X):
        """Predict the next value for each sequence in X."""
        y_pred, _ = self.forward(X)
        return y_pred

    # -- loss and gradients ----------------------------------------------
    def loss_and_grads(self, X, y):
        """Mean squared error and its gradients (full BPTT)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.ndim != 2 or y.shape[1] != self.output_size:
            raise ValueError(
                f"y must have shape (batch, {self.output_size})")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same batch size")
        batch = X.shape[0]
        y_pred, caches = self.forward(X)
        diff = y_pred - y
        loss = float(np.mean(diff ** 2))

        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dy = 2.0 * diff / batch
        # dL/dh at the last step comes through the output layer.
        h_last = caches[-1]["o"] * caches[-1]["tanh_c"]
        grads["Wy"] = dy.T @ h_last
        grads["by"] = np.sum(dy, axis=0)
        dh_next = dy @ p["Wy"]
        dc_next = np.zeros((batch, self.hidden_size))
        for t in reversed(range(len(caches))):
            cache = caches[t]
            concat, f, i, g, o = (cache["concat"], cache["f"], cache["i"],
                                  cache["g"], cache["o"])
            c_prev, tanh_c = cache["c_prev"], cache["tanh_c"]
            dh = dh_next
            do = dh * tanh_c
            dc = dh * o * (1.0 - tanh_c ** 2) + dc_next
            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dc_next = dc * f
            df_raw = df * f * (1.0 - f)
            di_raw = di * i * (1.0 - i)
            dg_raw = dg * (1.0 - g ** 2)
            do_raw = do * o * (1.0 - o)
            grads["Wf"] += df_raw.T @ concat
            grads["Wi"] += di_raw.T @ concat
            grads["Wg"] += dg_raw.T @ concat
            grads["Wo"] += do_raw.T @ concat
            grads["bf"] += np.sum(df_raw, axis=0)
            grads["bi"] += np.sum(di_raw, axis=0)
            grads["bg"] += np.sum(dg_raw, axis=0)
            grads["bo"] += np.sum(do_raw, axis=0)
            dconcat = (df_raw @ p["Wf"] + di_raw @ p["Wi"]
                       + dg_raw @ p["Wg"] + do_raw @ p["Wo"])
            dh_next = dconcat[:, self.input_size:]
        return loss, grads

    # -- training ----------------------------------------------------------
    def _adam_step(self, grads, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self._adam_t += 1
        for key in self.params:
            grad = np.clip(grads[key], -5.0, 5.0)
            self._adam_m[key] = beta1 * self._adam_m[key] + (1 - beta1) * grad
            self._adam_v[key] = beta2 * self._adam_v[key] + (1 - beta2) * grad ** 2
            m_hat = self._adam_m[key] / (1 - beta1 ** self._adam_t)
            v_hat = self._adam_v[key] / (1 - beta2 ** self._adam_t)
            self.params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(self, X, y, epochs=150, batch_size=64, lr=0.01, verbose=False):
        """Train with Adam on minibatches. Returns per-epoch mean losses."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if X.ndim != 3 or X.shape[2] != self.input_size:
            raise ValueError(
                f"X must have shape (batch, seq_len, {self.input_size})")
        if X.shape[0] != y.shape[0] or X.shape[0] == 0:
            raise ValueError("X and y must share a non-empty batch size")
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if lr <= 0:
            raise ValueError("lr must be positive")
        losses = []
        n = X.shape[0]
        for epoch in range(epochs):
            perm = self.rng.permutation(n)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                loss, grads = self.loss_and_grads(X[idx], y[idx])
                self._adam_step(grads, lr=lr)
                epoch_loss += loss * len(idx)
                seen += len(idx)
            losses.append(epoch_loss / seen)
            if verbose and (epoch == 0 or (epoch + 1) % 25 == 0):
                print(f"  epoch {epoch + 1:3d}/{epochs}: loss {losses[-1]:.6f}")
        return losses

    def mse(self, X, y):
        """Mean squared error of predictions on (X, y)."""
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        return float(np.mean((self.predict(X) - y) ** 2))


def make_sine_dataset(n=512, seq_len=10, step=0.3, seed=0):
    """Random sine-wave windows.

    Returns (X, y): X is (n, seq_len, 1) of consecutive sine values,
    y is (n, 1) with the next value after each window.
    """
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    if not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError("seq_len must be a positive integer")
    if step <= 0:
        raise ValueError("step must be positive")
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, size=n)
    t = phases[:, None] + step * np.arange(seq_len + 1)[None, :]
    values = np.sin(t)
    return values[:, :-1, None], values[:, -1, None]


def persistence_mse(X, y):
    """MSE of predicting the next value equals the last seen value."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean((X[:, -1, :] - y) ** 2))


def mean_mse(y):
    """MSE of always predicting the training mean (0 for a sine wave)."""
    y = np.asarray(y, dtype=float)
    return float(np.mean((y - np.mean(y)) ** 2))

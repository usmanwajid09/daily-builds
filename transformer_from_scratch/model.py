"""Tiny transformer encoder from scratch (numpy only).

A small encoder-only transformer for sequence classification: learned
input projection, fixed sinusoidal positional encoding, stacked encoder
blocks (multi-head self-attention + feed-forward, each with a residual
connection and layer normalisation), mean pooling and a linear head.

Everything is implemented with explicit forward/backward passes and
trained with Adam on cross-entropy loss. No deep-learning framework.
"""

import numpy as np

__all__ = [
    "softmax",
    "positional_encoding",
    "scaled_dot_product_attention",
    "TransformerClassifier",
    "make_classification_data",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def softmax(x, axis=-1):
    """Numerically stable softmax along ``axis``."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        raise ValueError("softmax needs at least a 1-D array")
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def positional_encoding(seq_len, d_model):
    """Sinusoidal positional encoding, shape (seq_len, d_model).

    Even dimensions use sine, odd dimensions cosine, with wavelengths
    growing geometrically from 2*pi to 2*pi * 10000.
    """
    if not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError(f"seq_len must be a positive int, got {seq_len!r}")
    if not isinstance(d_model, int) or d_model < 2 or d_model % 2 != 0:
        raise ValueError(
            f"d_model must be an even int >= 2, got {d_model!r}")
    pos = np.arange(seq_len)[:, None]
    div = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


def scaled_dot_product_attention(Q, K, V):
    """Scaled dot-product attention.

    Q, K, V: (..., seq_len, d_k). Returns (output, weights) where the
    weights have shape (..., seq_len, seq_len) and each row sums to 1.
    """
    Q = np.asarray(Q, dtype=float)
    K = np.asarray(K, dtype=float)
    V = np.asarray(V, dtype=float)
    if Q.shape != K.shape or Q.shape != V.shape:
        raise ValueError(
            f"Q, K, V must share a shape, got {Q.shape}, {K.shape}, {V.shape}")
    if Q.ndim < 2:
        raise ValueError("Q, K, V must be at least 2-D")
    d_k = Q.shape[-1]
    scores = np.matmul(Q, K.swapaxes(-1, -2)) / np.sqrt(d_k)
    weights = softmax(scores, axis=-1)
    return np.matmul(weights, V), weights


def _layernorm_forward(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    std_inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * std_inv
    out = gamma * xhat + beta
    cache = (x, xhat, mu, var, std_inv, gamma, beta, eps)
    return out, cache


def _layernorm_backward(dout, cache):
    x, xhat, mu, var, std_inv, gamma, beta, eps = cache
    n = x.shape[-1]
    dxhat = dout * gamma
    dx = (std_inv / n) * (
        n * dxhat
        - np.sum(dxhat, axis=-1, keepdims=True)
        - xhat * np.sum(dxhat * xhat, axis=-1, keepdims=True)
    )
    dgamma = np.sum(dout * xhat, axis=tuple(range(dout.ndim - 1)))
    dbeta = np.sum(dout, axis=tuple(range(dout.ndim - 1)))
    return dx, dgamma, dbeta


def _linear_forward(x, W, b):
    return x @ W + b, (x, W, b)


def _linear_backward(dout, cache):
    x, W, b = cache
    dx = dout @ W.T
    dW = x.reshape(-1, x.shape[-1]).T @ dout.reshape(-1, dout.shape[-1])
    db = dout.reshape(-1, dout.shape[-1]).sum(axis=0)
    return dx, dW, db


# ---------------------------------------------------------------------------
# transformer
# ---------------------------------------------------------------------------

class TransformerClassifier:
    """Encoder-only transformer for sequence classification.

    Parameters
    ----------
    input_dim : int
        Feature dimension of each time step.
    d_model : int
        Model width (must be divisible by ``n_heads`` and even, so the
        sinusoidal encoding works).
    n_heads : int
        Number of attention heads.
    d_ff : int
        Hidden width of the feed-forward block.
    n_layers : int
        Number of encoder blocks.
    n_classes : int
        Number of output classes.
    seq_len : int
        Fixed sequence length (positional encoding is precomputed).
    seed : int, optional
        Random seed for weight initialisation.
    """

    def __init__(self, input_dim, d_model=16, n_heads=2, d_ff=32,
                 n_layers=2, n_classes=2, seq_len=8, seed=0):
        for name, value in (("input_dim", input_dim), ("d_model", d_model),
                            ("n_heads", n_heads), ("d_ff", d_ff),
                            ("n_layers", n_layers), ("n_classes", n_classes),
                            ("seq_len", seq_len)):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if d_model % 2 != 0:
            raise ValueError(f"d_model ({d_model}) must be even")
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.seq_len = seq_len
        self.d_k = d_model // n_heads

        rng = np.random.default_rng(seed)
        scale = lambda fan_in: np.sqrt(2.0 / fan_in)
        p = {}
        p["We"] = rng.normal(0, scale(input_dim), (input_dim, d_model))
        p["be"] = np.zeros(d_model)
        for i in range(n_layers):
            pre = f"L{i}_"
            for name in ("Wq", "Wk", "Wv", "Wo"):
                p[pre + name] = rng.normal(0, scale(d_model), (d_model, d_model))
                p[pre + "b" + name[1:]] = np.zeros(d_model)
            p[pre + "W1"] = rng.normal(0, scale(d_model), (d_model, d_ff))
            p[pre + "b1"] = np.zeros(d_ff)
            p[pre + "W2"] = rng.normal(0, scale(d_ff), (d_ff, d_model))
            p[pre + "b2"] = np.zeros(d_model)
            p[pre + "g1"] = np.ones(d_model)
            p[pre + "b_ln1"] = np.zeros(d_model)
            p[pre + "g2"] = np.ones(d_model)
            p[pre + "b_ln2"] = np.zeros(d_model)
        p["Wh"] = rng.normal(0, scale(d_model), (d_model, n_classes))
        p["bh"] = np.zeros(n_classes)
        self.params = p
        self.pe = positional_encoding(seq_len, d_model)
        self._adam_m = {k: np.zeros_like(v) for k, v in p.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in p.items()}
        self._adam_t = 0

    # -- attention ------------------------------------------------------
    def _mha_forward(self, x, pre):
        p = self.params
        B, T, _ = x.shape
        Q = x @ p[pre + "Wq"] + p[pre + "bq"]
        K = x @ p[pre + "Wk"] + p[pre + "bk"]
        V = x @ p[pre + "Wv"] + p[pre + "bv"]

        def split(z):
            return z.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)

        Qh, Kh, Vh = split(Q), split(K), split(V)
        scores = np.matmul(Qh, Kh.transpose(0, 1, 3, 2)) / np.sqrt(self.d_k)
        attn = softmax(scores, axis=-1)
        Oh = np.matmul(attn, Vh)
        O = Oh.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
        out = O @ p[pre + "Wo"] + p[pre + "bo"]
        cache = (x, Qh, Kh, Vh, attn, Oh, O)
        return out, cache

    def _mha_backward(self, dout, cache, pre):
        x, Qh, Kh, Vh, attn, Oh, O = cache
        p = self.params
        B, T, _ = x.shape
        dO = dout @ p[pre + "Wo"].T
        dWo = O.reshape(-1, self.d_model).T @ dout.reshape(-1, self.d_model)
        dbo = dout.reshape(-1, self.d_model).sum(axis=0)
        dOh = dO.reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        dVh = np.matmul(attn.transpose(0, 1, 3, 2), dOh)
        dAttn = np.matmul(dOh, Vh.transpose(0, 1, 3, 2))
        dScores = attn * (dAttn - np.sum(dAttn * attn, axis=-1, keepdims=True))
        dQh = np.matmul(dScores, Kh) / np.sqrt(self.d_k)
        dKh = np.matmul(dScores.transpose(0, 1, 3, 2), Qh) / np.sqrt(self.d_k)

        def merge(z):
            return z.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)

        dQ, dK, dV = merge(dQh), merge(dKh), merge(dVh)
        grads = {}
        for name, dZ in (("Wq", dQ), ("Wk", dK), ("Wv", dV)):
            grads[pre + name] = (
                x.reshape(-1, self.d_model).T @ dZ.reshape(-1, self.d_model))
            grads[pre + "b" + name[1:]] = dZ.reshape(-1, self.d_model).sum(axis=0)
        dx = (dQ @ p[pre + "Wq"].T + dK @ p[pre + "Wk"].T
              + dV @ p[pre + "Wv"].T)
        grads[pre + "Wo"] = dWo
        grads[pre + "bo"] = dbo
        return dx, grads

    # -- encoder block ---------------------------------------------------
    def _block_forward(self, x, pre):
        p = self.params
        attn_out, c_mha = self._mha_forward(x, pre)
        x1 = x + attn_out
        n1, c_ln1 = _layernorm_forward(x1, p[pre + "g1"], p[pre + "b_ln1"])
        f, c_ff1 = _linear_forward(n1, p[pre + "W1"], p[pre + "b1"])
        relu = np.maximum(f, 0)
        f2, c_ff2 = _linear_forward(relu, p[pre + "W2"], p[pre + "b2"])
        x2 = n1 + f2
        out, c_ln2 = _layernorm_forward(x2, p[pre + "g2"], p[pre + "b_ln2"])
        cache = (c_mha, c_ln1, c_ff1, f, c_ff2, c_ln2, n1)
        return out, cache

    def _block_backward(self, dout, cache, pre):
        c_mha, c_ln1, c_ff1, f, c_ff2, c_ln2, n1 = cache
        p = self.params
        dx2, dg2, db_ln2 = _layernorm_backward(dout, c_ln2)
        # x2 = n1 + f2: dx2 flows to n1 directly and through the FFN.
        drelu, dW2, db2 = _linear_backward(dx2, c_ff2)
        df = drelu * (f > 0)
        dn1_from_ffn, dW1, db1 = _linear_backward(df, c_ff1)
        dn1 = dx2 + dn1_from_ffn
        dx1, dg1, db_ln1 = _layernorm_backward(dn1, c_ln1)
        dattn, g_mha = self._mha_backward(dx1, c_mha, pre)
        dx = dx1 + dattn
        grads = dict(g_mha)
        grads.update({pre + "W1": dW1, pre + "b1": db1,
                      pre + "W2": dW2, pre + "b2": db2,
                      pre + "g1": dg1, pre + "b_ln1": db_ln1,
                      pre + "g2": dg2, pre + "b_ln2": db_ln2})
        return dx, grads

    # -- full network ----------------------------------------------------
    def forward(self, X):
        """Return (logits, cache). X: (batch, seq_len, input_dim)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 3 or X.shape[1] != self.seq_len or X.shape[2] != self.input_dim:
            raise ValueError(
                f"expected X of shape (batch, {self.seq_len}, {self.input_dim}), "
                f"got {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or inf")
        p = self.params
        emb, c_emb = _linear_forward(X, p["We"], p["be"])
        h = emb + self.pe[None, :, :]
        block_caches = []
        for i in range(self.n_layers):
            h, c = self._block_forward(h, f"L{i}_")
            block_caches.append(c)
        pooled = h.mean(axis=1)
        logits, c_head = _linear_forward(pooled, p["Wh"], p["bh"])
        cache = (c_emb, block_caches, pooled, h, c_head)
        return logits, cache

    def _backward(self, dlogits, cache):
        c_emb, block_caches, pooled, h, c_head = cache
        grads = {}
        dpooled, dWh, dbh = _linear_backward(dlogits, c_head)
        grads["Wh"], grads["bh"] = dWh, dbh
        dh = np.repeat(dpooled[:, None, :] / self.seq_len, self.seq_len, axis=1)
        for i in reversed(range(self.n_layers)):
            dh, g = self._block_backward(dh, block_caches[i], f"L{i}_")
            grads.update(g)
        demb = dh
        _, dWe, dbe = _linear_backward(demb, c_emb)
        grads["We"], grads["be"] = dWe, dbe
        return grads

    def loss_and_grads(self, X, y):
        """Cross-entropy loss and analytic gradients for a batch."""
        y = np.asarray(y)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(
                f"y must be a 1-D array of length {X.shape[0]}, got {y.shape}")
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError(
                f"class labels must be in [0, {self.n_classes}), got range "
                f"[{y.min()}, {y.max()}]")
        logits, cache = self.forward(X)
        probs = softmax(logits, axis=1)
        n = X.shape[0]
        loss = -np.mean(np.log(probs[np.arange(n), y] + 1e-12))
        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1.0
        dlogits /= n
        grads = self._backward(dlogits, cache)
        return loss, grads

    def _adam_step(self, grads, lr):
        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            self._adam_m[k] = b1 * self._adam_m[k] + (1 - b1) * g
            self._adam_v[k] = b2 * self._adam_v[k] + (1 - b2) * g * g
            m_hat = self._adam_m[k] / (1 - b1 ** self._adam_t)
            v_hat = self._adam_v[k] / (1 - b2 ** self._adam_t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(self, X, y, epochs=60, batch_size=32, lr=0.01, seed=0,
            verbose=False):
        """Train with Adam; returns a list of per-epoch mean losses."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y have different batch sizes: {X.shape[0]} vs {y.shape[0]}")
        if epochs <= 0 or batch_size <= 0 or lr <= 0:
            raise ValueError("epochs, batch_size and lr must be positive")
        rng = np.random.default_rng(seed)
        losses = []
        n = X.shape[0]
        for epoch in range(epochs):
            perm = rng.permutation(n)
            total, nb = 0.0, 0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                loss, grads = self.loss_and_grads(X[idx], y[idx])
                self._adam_step(grads, lr)
                total += loss
                nb += 1
            losses.append(total / max(nb, 1))
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"epoch {epoch + 1}/{epochs} loss {losses[-1]:.4f}")
        return losses

    def predict(self, X):
        """Class predictions, shape (batch,)."""
        logits, _ = self.forward(X)
        return np.argmax(logits, axis=1)

    def accuracy(self, X, y):
        """Fraction of correct predictions."""
        return float(np.mean(self.predict(X) == np.asarray(y)))


def make_classification_data(n=400, seq_len=8, input_dim=4, seed=0):
    """Synthetic sequence-classification data.

    Each sequence is Gaussian noise. Class 0 carries a +1.5 bump on
    feature 0 at time step 2; class 1 carries the same bump at time
    step ``seq_len - 3``. The bump's *position* is the signal, so the
    model must use order (positional encoding) to solve it.

    Returns (X, y): X shape (n, seq_len, input_dim), y shape (n,).
    """
    if n <= 0 or seq_len < 4 or input_dim < 1:
        raise ValueError("need n > 0, seq_len >= 4 and input_dim >= 1")
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.5, size=(n, seq_len, input_dim))
    y = rng.integers(0, 2, size=n)
    for i in range(n):
        pos = 2 if y[i] == 0 else seq_len - 3
        X[i, pos, 0] += 1.5
    return X, y

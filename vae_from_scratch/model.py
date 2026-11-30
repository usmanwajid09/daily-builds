"""Variational autoencoder from scratch (numpy only) on synthetic 2-D data.

A one-hidden-layer encoder maps a 2-D point to a Gaussian in a 2-D latent
space (mean and log-variance); the reparameterisation trick samples a
latent code, and a one-hidden-layer decoder reconstructs the point. The
model is trained with Adam on reconstruction error plus the KL divergence
to a standard-normal prior, with all gradients derived by hand. The demo
data is a mixture of three Gaussian blobs in the plane.
"""

import numpy as np


def make_blobs_2d(n=600, seed=0):
    """Three Gaussian blobs in 2-D. Returns (X, centres)."""
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    rng = np.random.default_rng(seed)
    centres = np.array([[-2.0, -2.0], [2.0, -2.0], [0.0, 2.0]])
    labels = rng.integers(0, 3, size=n)
    X = centres[labels] + rng.normal(0.0, 0.5, size=(n, 2))
    return X, centres


class VAE:
    """Variational autoencoder: 2-D input, 2-D latent space."""

    def __init__(self, input_dim=2, hidden_dim=16, latent_dim=2, seed=None):
        for name, value in (("input_dim", input_dim), ("hidden_dim", hidden_dim),
                            ("latent_dim", latent_dim)):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.rng = np.random.default_rng(seed)
        scale = lambda fan_in: np.sqrt(1.0 / fan_in)
        self.params = {
            "W1": self.rng.normal(0, scale(input_dim), (hidden_dim, input_dim)),
            "b1": np.zeros(hidden_dim),
            "Wmu": self.rng.normal(0, scale(hidden_dim), (latent_dim, hidden_dim)),
            "bmu": np.zeros(latent_dim),
            "Wlv": self.rng.normal(0, scale(hidden_dim), (latent_dim, hidden_dim)),
            "blv": np.zeros(latent_dim),
            "W2": self.rng.normal(0, scale(latent_dim), (hidden_dim, latent_dim)),
            "b2": np.zeros(hidden_dim),
            "W3": self.rng.normal(0, scale(hidden_dim), (input_dim, hidden_dim)),
            "b3": np.zeros(input_dim),
        }
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_t = 0

    # -- forward ---------------------------------------------------------
    def _encode(self, X):
        p = self.params
        h1 = np.tanh(X @ p["W1"].T + p["b1"])
        mu = h1 @ p["Wmu"].T + p["bmu"]
        logvar = h1 @ p["Wlv"].T + p["blv"]
        return h1, mu, logvar

    def _decode(self, z):
        p = self.params
        h2 = np.tanh(z @ p["W2"].T + p["b2"])
        return h2, h2 @ p["W3"].T + p["b3"]

    def encode(self, X):
        """Return (mu, logvar) for each input row."""
        X = self._validate_X(X)
        _, mu, logvar = self._encode(X)
        return mu, logvar

    def decode(self, z):
        """Decode latent codes (batch, latent_dim) to data space."""
        z = np.asarray(z, dtype=float)
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError(f"z must have shape (batch, {self.latent_dim})")
        _, x_hat = self._decode(z)
        return x_hat

    def reconstruct(self, X):
        """Reconstruct inputs using the posterior mean (no sampling noise)."""
        X = self._validate_X(X)
        _, mu, _ = self._encode(X)
        _, x_hat = self._decode(mu)
        return x_hat

    def sample(self, n=10, seed=None):
        """Draw n fresh points from the learned model (prior -> decoder)."""
        if not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(n, self.latent_dim))
        return self.decode(z)

    def _validate_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.input_dim:
            raise ValueError(f"X must have shape (batch, {self.input_dim})")
        if X.shape[0] == 0:
            raise ValueError("X must have at least one row")
        return X

    # -- loss and gradients ----------------------------------------------
    def loss_and_grads(self, X, eps=None):
        """Total loss (reconstruction + KL) and its gradients.

        ``eps`` is the reparameterisation noise; pass a fixed array to make
        the loss deterministic (used by the gradient check in the tests).
        Returns (loss, recon, kl, grads).
        """
        X = self._validate_X(X)
        batch = X.shape[0]
        p = self.params
        if eps is None:
            eps = self.rng.normal(size=(batch, self.latent_dim))
        eps = np.asarray(eps, dtype=float)
        if eps.shape != (batch, self.latent_dim):
            raise ValueError(f"eps must have shape ({batch}, {self.latent_dim})")

        h1, mu, logvar = self._encode(X)
        std = np.exp(0.5 * logvar)
        z = mu + std * eps
        h2, x_hat = self._decode(z)

        recon = float(np.mean(np.sum((x_hat - X) ** 2, axis=1)))
        kl = float(np.mean(0.5 * np.sum(
            mu ** 2 + np.exp(logvar) - logvar - 1.0, axis=1)))
        loss = recon + kl

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        # Reconstruction gradient: d recon / d x_hat = 2 (x_hat - X) / batch.
        dx_hat = 2.0 * (x_hat - X) / batch
        grads["W3"] = dx_hat.T @ h2
        grads["b3"] = np.sum(dx_hat, axis=0)
        dh2 = (dx_hat @ p["W3"]) * (1.0 - h2 ** 2)
        grads["W2"] = dh2.T @ z
        grads["b2"] = np.sum(dh2, axis=0)
        dz = dh2 @ p["W2"]
        # Latent gradients: decoder path plus the KL term.
        dmu = dz + mu / batch
        dlogvar = dz * eps * 0.5 * std + 0.5 * (np.exp(logvar) - 1.0) / batch
        grads["Wmu"] = dmu.T @ h1
        grads["bmu"] = np.sum(dmu, axis=0)
        grads["Wlv"] = dlogvar.T @ h1
        grads["blv"] = np.sum(dlogvar, axis=0)
        dh1 = (dmu @ p["Wmu"] + dlogvar @ p["Wlv"]) * (1.0 - h1 ** 2)
        grads["W1"] = dh1.T @ X
        grads["b1"] = np.sum(dh1, axis=0)
        return loss, recon, kl, grads

    def loss_terms(self, X):
        """Return (total, reconstruction, KL) using the posterior mean."""
        X = self._validate_X(X)
        x_hat = self.reconstruct(X)
        recon = float(np.mean(np.sum((x_hat - X) ** 2, axis=1)))
        mu, logvar = self.encode(X)
        kl = float(np.mean(0.5 * np.sum(
            mu ** 2 + np.exp(logvar) - logvar - 1.0, axis=1)))
        return recon + kl, recon, kl

    # -- training ----------------------------------------------------------
    def _adam_step(self, grads, lr=0.005, beta1=0.9, beta2=0.999, eps=1e-8):
        self._adam_t += 1
        for key in self.params:
            grad = np.clip(grads[key], -5.0, 5.0)
            self._adam_m[key] = beta1 * self._adam_m[key] + (1 - beta1) * grad
            self._adam_v[key] = beta2 * self._adam_v[key] + (1 - beta2) * grad ** 2
            m_hat = self._adam_m[key] / (1 - beta1 ** self._adam_t)
            v_hat = self._adam_v[key] / (1 - beta2 ** self._adam_t)
            self.params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(self, X, epochs=300, batch_size=64, lr=0.005, verbose=False):
        """Train with Adam on minibatches. Returns per-epoch mean losses."""
        X = self._validate_X(X)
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
                loss, _, _, grads = self.loss_and_grads(X[idx])
                self._adam_step(grads, lr=lr)
                epoch_loss += loss * len(idx)
                seen += len(idx)
            losses.append(epoch_loss / seen)
            if verbose and (epoch == 0 or (epoch + 1) % 50 == 0):
                print(f"  epoch {epoch + 1:3d}/{epochs}: loss {losses[-1]:.4f}")
        return losses

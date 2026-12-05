"""Affinity propagation clustering from scratch (numpy only).

Unlike k-means, the number of clusters is *not* chosen in advance: data
points exchange messages until a set of exemplars emerges. Similarity
is the negative squared Euclidean distance; the preference (similarity
of a point to itself) controls how many clusters form.
"""
import numpy as np


class AffinityPropagation:
    """Affinity propagation (Frey & Dueck, 2007).

    Parameters
    ----------
    damping : float
        Damping factor in [0.5, 1). Higher = more stable, slower.
    max_iter : int
        Maximum message-passing iterations.
    convergence_iter : int
        Stop when the exemplar set is unchanged for this many iterations.
    preference : float or None
        Self-similarity. None (default) uses the median similarity, which
        gives a moderate number of clusters.
    random_state : int or None
        Seed used only to break ties deterministically.
    """

    def __init__(self, damping=0.5, max_iter=200, convergence_iter=15,
                 preference=None, random_state=None):
        if not 0.5 <= damping < 1.0:
            raise ValueError(f"damping must be in [0.5, 1), got {damping!r}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
        if convergence_iter < 1:
            raise ValueError("convergence_iter must be >= 1, "
                             f"got {convergence_iter!r}")
        if preference is not None and not np.isfinite(preference):
            raise ValueError("preference must be finite or None")
        self.damping = float(damping)
        self.max_iter = int(max_iter)
        self.convergence_iter = int(convergence_iter)
        self.preference = preference
        self.random_state = random_state
        self.cluster_centers_indices_ = None
        self.labels_ = None
        self.n_iter_ = 0

    @staticmethod
    def _validate_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if X.shape[0] < 2:
            raise ValueError("X must contain at least 2 samples")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        return X

    def fit(self, X):
        X = self._validate_X(X)
        n = X.shape[0]
        # Similarity: negative squared Euclidean distance.
        sq = (X ** 2).sum(axis=1)
        S = -(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T))
        np.fill_diagonal(S, 0.0)  # set below; diagonal overwritten next
        pref = (self.preference if self.preference is not None
                else float(np.median(S)))
        np.fill_diagonal(S, pref)
        # Tiny deterministic jitter breaks exact ties in favour of the
        # lower index, keeping results reproducible.
        rng = np.random.default_rng(self.random_state)
        S = S + rng.normal(0, 1e-12, size=S.shape)

        R = np.zeros((n, n))  # responsibility
        A = np.zeros((n, n))  # availability
        exemplar_history = []
        for it in range(1, self.max_iter + 1):
            # --- Responsibility update: R(i,k) = S(i,k) - max_{k'!=k} (A(i,k') + S(i,k')) ---
            AS = A + S
            idx_max = np.argmax(AS, axis=1)
            max1 = AS[np.arange(n), idx_max]
            AS2 = AS.copy()
            AS2[np.arange(n), idx_max] = -np.inf
            max2 = np.max(AS2, axis=1)
            R_new = S - np.where(
                np.arange(n)[None, :] == idx_max[:, None],
                max2[:, None], max1[:, None])
            R = self.damping * R + (1 - self.damping) * R_new
            # --- Availability update ---
            Rp = np.maximum(R, 0)
            np.fill_diagonal(Rp, np.diag(R))  # R(k,k) is kept, not clipped
            A_new = np.minimum(0, Rp.sum(axis=0, keepdims=True) - Rp)
            np.fill_diagonal(A_new, Rp.sum(axis=0) - np.diag(Rp))
            A = self.damping * A + (1 - self.damping) * A_new
            # --- Exemplars: points where R(k,k) + A(k,k) > 0 ---
            exemplar = np.diag(A) + np.diag(R) > 0
            self.n_iter_ = it
            # Only count iterations that actually produced exemplars:
            # the empty set is trivially "unchanged" early on, before any
            # message has propagated, and must not trigger convergence.
            if exemplar.any():
                exemplar_history.append(exemplar.copy())
                if len(exemplar_history) > self.convergence_iter:
                    exemplar_history.pop(0)
                    if all(np.array_equal(e, exemplar)
                           for e in exemplar_history):
                        break
        exemplars = np.where(np.diag(A) + np.diag(R) > 0)[0]
        if len(exemplars) == 0:  # pragma: no cover - degenerate fallback
            exemplars = np.array([int(np.argmax(np.diag(A) + np.diag(R)))])
        self.cluster_centers_indices_ = exemplars
        # Assign each point to its most similar exemplar.
        sim_to_ex = S[:, exemplars]
        self.labels_ = exemplars[np.argmax(sim_to_ex, axis=1)]
        # Remap exemplar ids to 0..k-1 for readability.
        _, self.labels_ = np.unique(self.labels_, return_inverse=True)
        return self

    def predict(self, X):
        """Assign new points to the nearest exemplar (by similarity)."""
        if self.cluster_centers_indices_ is None:
            raise ValueError("model is not fitted yet; call fit() first")
        raise NotImplementedError(
            "AffinityPropagation does not support predict() on new data: "
            "exemplars are defined only for the fitted points. Use labels_ "
            "for the training set.")

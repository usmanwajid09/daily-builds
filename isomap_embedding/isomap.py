"""Isomap (Tenenbaum, de Silva & Langford, 2000).

1. Build a symmetric k-nearest-neighbour graph (Euclidean edge weights).
2. Approximate geodesic distances with Dijkstra shortest paths.
3. Embed with classical MDS on those geodesic distances, so points far
   apart along a curved manifold stay far apart in the embedding.

Raises if the kNN graph is disconnected (increase n_neighbors).
``stress_`` is Kruskal stress between geodesic and embedded distances.
"""
import heapq
import numpy as np


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2D array, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _pairwise_distances(X):
    sq = np.sum(X ** 2, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0.0)
    return np.sqrt(d2)


def _dijkstra(adjacency, source):
    n = len(adjacency)
    dist = np.full(n, np.inf); dist[source] = 0.0
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adjacency[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                heapq.heappush(heap, (dist[v], v))
    return dist


class Isomap:
    def __init__(self, n_components=2, n_neighbors=5):
        if int(n_components) < 1:
            raise ValueError("n_components must be >= 1")
        if int(n_neighbors) < 1:
            raise ValueError("n_neighbors must be >= 1")
        self.n_components, self.n_neighbors = int(n_components), int(n_neighbors)

    def fit(self, X):
        X = _validate_X(X)
        n = len(X)
        if self.n_neighbors >= n:
            raise ValueError(f"n_neighbors ({self.n_neighbors}) must be < n_samples ({n})")
        if self.n_components >= n:
            raise ValueError("n_components must be < n_samples")
        D = _pairwise_distances(X)
        # Symmetric kNN graph.
        adjacency = [dict() for _ in range(n)]
        neighbours = np.argsort(D, axis=1)[:, 1:self.n_neighbors + 1]
        for i in range(n):
            for j in neighbours[i]:
                w = float(D[i, j])
                adjacency[i][int(j)] = w
                adjacency[int(j)][i] = w
        adjacency = [list(a.items()) for a in adjacency]
        geo = np.vstack([_dijkstra(adjacency, s) for s in range(n)])
        if not np.all(np.isfinite(geo)):
            raise ValueError("kNN graph is disconnected; increase n_neighbors")
        # Classical MDS.
        J = np.eye(n) - np.ones((n, n)) / n
        B = -0.5 * J @ (geo ** 2) @ J
        eigvals, eigvecs = np.linalg.eigh(B)
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        k = self.n_components
        top = np.maximum(eigvals[:k], 0.0)
        embedding = eigvecs[:, :k] * np.sqrt(top)
        self.embedding_ = embedding
        self.geodesic_distances_ = geo
        self.eigenvalues_ = eigvals
        self.n_features_in_ = X.shape[1]
        self.X_fit_ = X
        embedded_D = _pairwise_distances(embedding)
        denom = np.sum(geo ** 2)
        self.stress_ = float(np.sqrt(np.sum((geo - embedded_D) ** 2) / denom)) if denom else 0.0
        return self

    def fit_transform(self, X):
        return self.fit(X).embedding_

    def transform(self, X):
        """Approximate out-of-sample embedding.

        Geodesic distance from a new point to each training point is
        approximated via its nearest training neighbours, then placed by
        the classical-MDS out-of-sample formula.
        """
        if not hasattr(self, "embedding_"):
            raise ValueError("Isomap is not fitted yet; call fit(X) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        # distances new -> train
        sq_new = np.sum(X ** 2, axis=1)[:, None]
        sq_tr = np.sum(self.X_fit_ ** 2, axis=1)[None]
        d = np.sqrt(np.maximum(sq_new + sq_tr - 2 * X @ self.X_fit_.T, 0.0))
        k = min(self.n_neighbors, len(self.X_fit_))
        nearest = np.argsort(d, axis=1)[:, :k]
        geo_new = np.full_like(d, np.inf)
        for i in range(len(X)):
            for j in nearest[i]:
                geo_new[i] = np.minimum(geo_new[i], d[i, j] + self.geodesic_distances_[j])
        # Out-of-sample MDS: b = -0.5 * (d^2 - row_mean(D^2) - mean(d^2) + grand_mean)
        D2 = self.geodesic_distances_ ** 2
        b = -0.5 * (geo_new ** 2 - D2.mean(axis=1)[None] - (geo_new ** 2).mean(axis=1, keepdims=True)
                    + D2.mean())
        # Solve embedding_ @ z ~= b_i  (least squares, embedding columns orthogonal)
        return b @ self.embedding_ @ np.linalg.pinv(self.embedding_.T @ self.embedding_)

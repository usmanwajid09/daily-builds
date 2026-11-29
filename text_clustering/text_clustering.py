"""Document clustering: TF-IDF vectors + k-means (k-means++ init),
cluster keywords from centroid weights, and silhouette-style cohesion
reporting. numpy only.
"""

import math
import re

import numpy as np

__all__ = ["TextClusterer", "cluster_documents"]

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "of",
    "to", "in", "on", "at", "by", "for", "with", "from", "as", "is",
    "are", "was", "were", "be", "been", "being", "it", "its", "this",
    "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "my", "your", "his", "her", "our", "their", "not", "no", "so",
    "very", "just", "can", "could", "will", "would", "should",
    "have", "has", "had", "do", "does", "did", "about", "into",
    "over", "under", "between", "after", "before", "when", "while",
    "there", "here", "all", "any", "some", "more", "most", "other",
    "than", "up", "down", "out", "off", "also", "one", "two",
}

_TOKEN_RE = re.compile(r"[a-z]+")


def _tokenize(text):
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


class TextClusterer:
    """TF-IDF + k-means document clustering.

    ``fit(documents, k)`` assigns each document to one of ``k``
    clusters. ``cluster_keywords`` returns the most characteristic
    terms per cluster; ``cohesion`` and ``silhouette_score`` report
    cluster quality.
    """

    def __init__(self, random_state=42, max_iter=100):
        self.random_state = random_state
        self.max_iter = max_iter
        self.vocabulary_ = None
        self.tfidf_ = None
        self.labels_ = None
        self.centroids_ = None
        self.k_ = None

    def _tfidf(self, documents):
        tokenized = [_tokenize(doc) for doc in documents]
        vocab = sorted({tok for doc in tokenized for tok in doc})
        index = {tok: i for i, tok in enumerate(vocab)}
        n, m = len(documents), len(vocab)
        tf = np.zeros((n, m))
        for d, tokens in enumerate(tokenized):
            for tok in tokens:
                tf[d, index[tok]] += 1.0
        # Sublinear TF scaling + L2-normalized rows (log only where tf > 0).
        log_tf = np.zeros_like(tf)
        np.log(tf, out=log_tf, where=tf > 0)
        tf = np.where(tf > 0, 1.0 + log_tf, 0.0)
        df = (tf > 0).sum(axis=0)
        idf = np.log((1.0 + n) / (1.0 + df)) + 1.0
        matrix = tf * idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms, vocab

    def _kmeans_plusplus(self, X, k, rng):
        n = X.shape[0]
        centers = [X[rng.integers(n)]]
        closest_sq = np.sum((X - centers[0]) ** 2, axis=1)
        for _ in range(1, k):
            total = closest_sq.sum()
            if total == 0:
                centers.append(X[rng.integers(n)])
                continue
            probs = closest_sq / total
            idx = rng.choice(n, p=probs)
            centers.append(X[idx])
            closest_sq = np.minimum(closest_sq, np.sum((X - X[idx]) ** 2, axis=1))
        return np.array(centers)

    def fit(self, documents, k):
        """Cluster ``documents`` into ``k`` clusters.

        Returns ``self``. Labels are in ``self.labels_``.
        """
        if not isinstance(documents, (list, tuple)) or not documents:
            raise ValueError("documents must be a non-empty list of strings")
        for doc in documents:
            if not isinstance(doc, str):
                raise TypeError("documents must be strings, got %r" % type(doc).__name__)
            if not doc.strip():
                raise ValueError("documents must not contain empty strings")
        if isinstance(k, bool) or not isinstance(k, int) or k < 2:
            raise ValueError("k must be an int >= 2, got %r" % (k,))
        if k > len(documents):
            raise ValueError(
                "k=%d exceeds the number of documents (%d)" % (k, len(documents))
            )
        X, vocab = self._tfidf(documents)
        if X.shape[1] == 0:
            raise ValueError("documents contain no indexable terms after stopword removal")
        rng = np.random.default_rng(self.random_state)
        centroids = self._kmeans_plusplus(X, k, rng)
        labels = np.zeros(X.shape[0], dtype=int)
        for _ in range(self.max_iter):
            dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
            new_labels = dists.argmin(axis=1)
            new_centroids = centroids.copy()
            for c in range(k):
                members = X[new_labels == c]
                if len(members):
                    new_centroids[c] = members.mean(axis=0)
                    norm = np.linalg.norm(new_centroids[c])
                    if norm > 0:
                        new_centroids[c] /= norm
            if np.array_equal(new_labels, labels) and np.allclose(new_centroids, centroids):
                labels, centroids = new_labels, new_centroids
                break
            labels, centroids = new_labels, new_centroids
        self.vocabulary_ = vocab
        self.tfidf_ = X
        self.labels_ = labels
        self.centroids_ = centroids
        self.k_ = k
        return self

    def cluster_keywords(self, cluster, top_n=5):
        """Top ``top_n`` terms for ``cluster`` by centroid weight."""
        if self.centroids_ is None:
            raise ValueError("fit the clusterer before asking for keywords")
        if isinstance(cluster, bool) or not isinstance(cluster, int) or not (0 <= cluster < self.k_):
            raise ValueError("cluster must be an int in [0, %d)" % self.k_)
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive int, got %r" % (top_n,))
        weights = self.centroids_[cluster]
        order = np.argsort(-weights)[:top_n]
        return [(self.vocabulary_[i], float(weights[i])) for i in order if weights[i] > 0]

    def cohesion(self, cluster):
        """Mean cosine similarity of a cluster's documents to its
        centroid (1.0 = perfectly tight, 0.0 = unrelated)."""
        if self.centroids_ is None:
            raise ValueError("fit the clusterer before asking for cohesion")
        if isinstance(cluster, bool) or not isinstance(cluster, int) or not (0 <= cluster < self.k_):
            raise ValueError("cluster must be an int in [0, %d)" % self.k_)
        members = self.tfidf_[self.labels_ == cluster]
        if len(members) == 0:
            return 0.0
        sims = members @ self.centroids_[cluster]
        return float(sims.mean())

    def silhouette_score(self):
        """Mean silhouette score over all documents, using cosine
        distance (1 - cosine similarity). Range [-1, 1]; higher means
        better separated, tighter clusters."""
        if self.tfidf_ is None:
            raise ValueError("fit the clusterer before scoring")
        X, labels = self.tfidf_, self.labels_
        sim = X @ X.T
        dist = 1.0 - np.clip(sim, -1.0, 1.0)
        scores = []
        for i in range(len(X)):
            same = labels == labels[i]
            same[i] = False
            a = float(dist[i][same].mean()) if same.any() else 0.0
            b = min(
                (float(dist[i][labels == c].mean()) for c in range(self.k_) if c != labels[i] and (labels == c).any()),
                default=0.0,
            )
            denom = max(a, b)
            scores.append((b - a) / denom if denom > 0 else 0.0)
        return float(np.mean(scores))

    def summary(self):
        """Per-cluster dicts: size, keywords, cohesion."""
        if self.labels_ is None:
            raise ValueError("fit the clusterer before summarizing")
        return [
            {
                "cluster": c,
                "size": int((self.labels_ == c).sum()),
                "keywords": [w for w, _ in self.cluster_keywords(c)],
                "cohesion": round(self.cohesion(c), 3),
            }
            for c in range(self.k_)
        ]


def cluster_documents(documents, k, random_state=42):
    """Cluster ``documents`` into ``k`` clusters; returns a fitted
    TextClusterer."""
    return TextClusterer(random_state=random_state).fit(documents, k)

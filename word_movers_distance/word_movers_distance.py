"""Word Mover's Distance (WMD) from scratch, exact solver included.

A document is a probability distribution over its words (normalised
counts). WMD is the minimum total "transport cost" of moving one
document's word mass onto the other's, where moving mass between
two words costs their Euclidean embedding distance. Semantically
similar documents (king/queen vs man/woman) are close even with no
shared words.

The exact optimum is found with a min-cost-flow solver (successive
shortest augmenting paths, Bellman-Ford) written here -- no scipy.
A greedy transport is also provided as a fast approximation; it is
an upper bound on the exact distance. Both are fine for the small
documents this module targets.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_EPS = 1e-12


def _validate_embeddings(embeddings):
    if not isinstance(embeddings, dict) or not embeddings:
        raise ValueError("embeddings must be a non-empty dict word -> vector")
    dim = None
    clean = {}
    for word, vector in embeddings.items():
        if not isinstance(word, str) or not word:
            raise TypeError("embedding keys must be non-empty strings")
        if isinstance(vector, (str, bytes)) or not hasattr(vector, "__iter__"):
            raise TypeError(f"embedding for {word!r} must be a sequence of numbers")
        values = list(vector)
        if not values:
            raise ValueError(f"embedding for {word!r} must not be empty")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"embedding for {word!r} must contain numbers")
            if not math.isfinite(value):
                raise ValueError(f"embedding for {word!r} must be finite")
        if dim is None:
            dim = len(values)
        elif len(values) != dim:
            raise ValueError(
                f"embedding dimension mismatch: {word!r} has "
                f"{len(values)}, expected {dim}")
        clean[word.lower()] = [float(v) for v in values]
    return clean


def _distribution(document, embeddings, oov, name):
    if oov not in ("raise", "skip"):
        raise ValueError("oov must be 'raise' or 'skip'")
    if isinstance(document, str):
        tokens = _TOKEN_RE.findall(document.lower())
    elif hasattr(document, "__iter__"):
        tokens = list(document)
        for tok in tokens:
            if not isinstance(tok, str):
                raise TypeError(f"{name} tokens must be strings")
        tokens = [tok.lower() for tok in tokens]
    else:
        raise TypeError(f"{name} must be a string or an iterable of tokens")
    if not tokens:
        raise ValueError(f"{name} must contain at least one token")
    counts = Counter(tokens)
    unknown = sorted(w for w in counts if w not in embeddings)
    if unknown and oov == "raise":
        raise ValueError(f"{name} has words missing from embeddings: {unknown}")
    counts = {w: c for w, c in counts.items() if w in embeddings}
    if not counts:
        raise ValueError(f"{name} has no words present in embeddings")
    total = sum(counts.values())
    return {w: c / total for w, c in counts.items()}


def _euclidean(vec_a, vec_b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(vec_a, vec_b)))


def _cost_matrix(dist_a, dist_b, embeddings):
    return {(wa, wb): _euclidean(embeddings[wa], embeddings[wb])
            for wa in dist_a for wb in dist_b}


def _greedy_transport(dist_a, dist_b, costs):
    supply = dict(dist_a)
    demand = dict(dist_b)
    total = 0.0
    for (wa, wb), cost in sorted(costs.items(), key=lambda item: item[1]):
        moved = min(supply[wa], demand[wb])
        if moved > _EPS:
            total += moved * cost
            supply[wa] -= moved
            demand[wb] -= moved
    return total


def _exact_transport(dist_a, dist_b, costs):
    """Min-cost flow: source -> supply words -> demand words -> sink."""
    supply_words = list(dist_a)
    demand_words = list(dist_b)
    n_supply, n_demand = len(supply_words), len(demand_words)
    source = 0
    sink = 1 + n_supply + n_demand
    graph = [[] for _ in range(sink + 1)]

    def add_edge(u, v, cap, cost):
        graph[u].append([v, cap, cost, len(graph[v])])
        graph[v].append([u, 0.0, -cost, len(graph[u]) - 1])

    for i, word in enumerate(supply_words):
        add_edge(source, 1 + i, dist_a[word], 0.0)
    for j, word in enumerate(demand_words):
        add_edge(1 + n_supply + j, sink, dist_b[word], 0.0)
    for i, wa in enumerate(supply_words):
        for j, wb in enumerate(demand_words):
            add_edge(1 + i, 1 + n_supply + j, math.inf, costs[(wa, wb)])

    flow = 0.0
    total_cost = 0.0
    while flow < 1.0 - _EPS:
        # Bellman-Ford shortest path (handles negative reverse edges).
        dist = [math.inf] * len(graph)
        parent = [None] * len(graph)
        dist[source] = 0.0
        for _ in range(len(graph)):
            updated = False
            for u, edges in enumerate(graph):
                if dist[u] == math.inf:
                    continue
                for idx, (v, cap, cost, _rev) in enumerate(edges):
                    if cap > _EPS and dist[u] + cost < dist[v] - _EPS:
                        dist[v] = dist[u] + cost
                        parent[v] = (u, idx)
                        updated = True
            if not updated:
                break
        if parent[sink] is None:
            raise ValueError("no feasible transport plan found")
        # Bottleneck capacity along the path.
        moved = 1.0 - flow
        node = sink
        while node != source:
            u, idx = parent[node]
            moved = min(moved, graph[u][idx][1])
            node = u
        node = sink
        while node != source:
            u, idx = parent[node]
            edge = graph[u][idx]
            edge[1] -= moved
            graph[node][edge[3]][1] += moved
            total_cost += moved * edge[2]
            node = u
        flow += moved
    return total_cost


def word_movers_distance(doc_a, doc_b, embeddings, oov="raise",
                         method="exact"):
    """WMD between two documents given a word -> vector dict.

    Documents may be strings or token iterables. ``oov='raise'``
    (default) rejects words missing from ``embeddings``;
    ``oov='skip'`` drops them and renormalises. ``method`` is
    ``'exact'`` (min-cost flow) or ``'greedy'`` (approximation,
    always >= exact). Identical documents have distance 0.
    """
    if method not in ("exact", "greedy"):
        raise ValueError("method must be 'exact' or 'greedy'")
    clean = _validate_embeddings(embeddings)
    dist_a = _distribution(doc_a, clean, oov, "doc_a")
    dist_b = _distribution(doc_b, clean, oov, "doc_b")
    costs = _cost_matrix(dist_a, dist_b, clean)
    if method == "greedy":
        return _greedy_transport(dist_a, dist_b, costs)
    return _exact_transport(dist_a, dist_b, costs)


def wmd_matrix(documents, embeddings, oov="raise", method="exact"):
    """Pairwise WMD matrix (list of lists) for a list of documents."""
    if isinstance(documents, str) or not hasattr(documents, "__iter__"):
        raise TypeError("documents must be an iterable of documents")
    documents = list(documents)
    if not documents:
        raise ValueError("documents must not be empty")
    size = len(documents)
    matrix = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1, size):
            value = word_movers_distance(documents[i], documents[j],
                                         embeddings, oov=oov, method=method)
            matrix[i][j] = matrix[j][i] = value
    return matrix


def nearest_document(query, documents, embeddings, oov="raise"):
    """Return ``(index, document, distance)`` of the closest document."""
    if isinstance(documents, str) or not hasattr(documents, "__iter__"):
        raise TypeError("documents must be an iterable of documents")
    documents = list(documents)
    if not documents:
        raise ValueError("documents must not be empty")
    best = None
    for i, doc in enumerate(documents):
        distance = word_movers_distance(query, doc, embeddings, oov=oov)
        if best is None or distance < best[2]:
            best = (i, doc, distance)
    return best

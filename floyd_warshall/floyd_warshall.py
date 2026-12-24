"""Floyd-Warshall all-pairs shortest paths (numpy, vectorised inner loop).

Input is a square adjacency matrix: ``graph[i][j]`` is the weight of
the direct edge ``i -> j``, or ``math.inf`` when there is no edge.
Weights may be negative, but a negative cycle makes shortest paths
undefined and raises :class:`NegativeCycleError`.

The classic triple loop is vectorised over the ``(i, j)`` plane: for
each intermediate node ``k`` the candidate ``dist[i][k] + dist[k][j]``
is computed for all pairs at once.  A companion ``next_hop`` matrix
records the first node after ``i`` on the best known path to ``j``,
which is enough to reconstruct any pair's full path.
"""

import math

import numpy as np

__all__ = [
    "NegativeCycleError",
    "floyd_warshall",
    "from_edges",
    "reconstruct_path",
    "shortest_path",
]


class NegativeCycleError(ValueError):
    """Raised when the graph contains a negative-weight cycle.

    ``node`` is one node lying on (or reaching) such a cycle, i.e.
    ``dist[node][node] < 0`` after the relaxation passes.
    """

    def __init__(self, message="graph contains a negative-weight cycle",
                 node=None):
        super().__init__(message)
        self.node = node


def _contains_bool(value):
    """True if a nested list/tuple holds a bool (numpy would promote it)."""
    if isinstance(value, bool):
        return True
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    return False


def _validate_matrix(graph):
    if isinstance(graph, (str, bytes)) or graph is None \
            or _contains_bool(graph):
        raise ValueError("graph must be a square 2-D adjacency matrix "
                         "of real numbers or math.inf")
    try:
        raw = np.asarray(graph)
    except (ValueError, TypeError):
        raise ValueError("graph must be a square 2-D adjacency matrix") \
            from None
    if raw.dtype == object or raw.dtype.kind not in "fiu":
        # Rejects strings, bools, complex, ragged/object arrays.
        raise ValueError("graph entries must be real numbers or math.inf")
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError(
            f"graph must be square, got shape {raw.shape}")
    if raw.shape[0] == 0:
        raise ValueError("graph must contain at least one node")
    dist = raw.astype(float).copy()
    if np.isnan(dist).any():
        raise ValueError("graph entries must not be NaN "
                         "(use math.inf for a missing edge)")
    if np.isneginf(dist).any():
        raise ValueError("graph entries must not be -inf "
                         "(use math.inf for a missing edge)")
    return dist


def floyd_warshall(graph):
    """All-pairs shortest paths for an adjacency matrix.

    Returns ``(dist, next_hop)``: ``dist`` is a float ndarray with
    ``dist[i][j]`` the shortest ``i -> j`` distance (``math.inf`` if
    unreachable, ``0.0`` on the diagonal) and ``next_hop`` an int
    ndarray whose ``[i][j]`` entry is the first node after ``i`` on a
    shortest path to ``j`` (``-1`` if unreachable, ``i`` if ``i == j``).

    A positive diagonal entry (a costly self-loop) is ignored in
    favour of staying put; a negative one is a negative cycle.
    Raises :class:`NegativeCycleError` if any negative cycle exists.
    The input is not modified.
    """
    dist = _validate_matrix(graph)
    n = dist.shape[0]
    np.fill_diagonal(dist, np.minimum(np.diag(dist), 0.0))

    next_hop = np.full((n, n), -1, dtype=int)
    finite = np.isfinite(dist)
    rows, cols = np.nonzero(finite)
    next_hop[rows, cols] = cols
    np.fill_diagonal(next_hop, np.arange(n))

    for k in range(n):
        # via_k[i, j] = dist[i, k] + dist[k, j]; inf + finite stays inf.
        via_k = dist[:, k:k + 1] + dist[k:k + 1, :]
        improved = via_k < dist - 1e-12
        if improved.any():
            dist = np.where(improved, via_k, dist)
            # First hop toward j via k is the first hop toward k.
            next_hop = np.where(improved, next_hop[:, k:k + 1], next_hop)

    diag = np.diag(dist)
    bad = np.nonzero(diag < -1e-12)[0]
    if len(bad):
        node = int(bad[0])
        raise NegativeCycleError(
            f"negative-weight cycle through node {node} "
            f"(dist[{node}][{node}] = {diag[node]:g})", node=node)
    np.fill_diagonal(dist, 0.0)
    return dist, next_hop


def from_edges(num_nodes, edges):
    """Build an adjacency matrix from ``(u, v, weight)`` triples.

    Parallel edges keep the smallest weight.  The result can be passed
    straight to :func:`floyd_warshall`.
    """
    if not isinstance(num_nodes, int) or isinstance(num_nodes, bool) \
            or num_nodes < 1:
        raise ValueError("num_nodes must be a positive integer")
    if isinstance(edges, (str, bytes)) or edges is None:
        raise ValueError("edges must be an iterable of (u, v, weight) triples")
    try:
        edge_list = list(edges)
    except TypeError:
        raise ValueError(
            "edges must be an iterable of (u, v, weight) triples") from None
    graph = np.full((num_nodes, num_nodes), math.inf)
    np.fill_diagonal(graph, 0.0)
    for i, edge in enumerate(edge_list):
        if isinstance(edge, (str, bytes)):
            raise ValueError(f"edge {i} must be a (u, v, weight) triple")
        try:
            u, v, w = edge
        except (TypeError, ValueError):
            raise ValueError(
                f"edge {i} must be a (u, v, weight) triple, got {edge!r}"
            ) from None
        for node in (u, v):
            if not isinstance(node, int) or isinstance(node, bool) \
                    or not 0 <= node < num_nodes:
                raise ValueError(
                    f"edge {i}: node {node!r} is outside range({num_nodes})")
        if isinstance(w, bool) or not isinstance(w, (int, float)) \
                or not math.isfinite(w):
            raise ValueError(
                f"edge {i}: weight must be a finite number, got {w!r}")
        if w < graph[u, v]:
            graph[u, v] = float(w)
    return graph


def _validate_pair(next_hop, i, j):
    arr = np.asarray(next_hop)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
        raise ValueError("next_hop must be a square matrix from "
                         "floyd_warshall()")
    n = arr.shape[0]
    for name, node in (("i", i), ("j", j)):
        if not isinstance(node, int) or isinstance(node, bool) \
                or not 0 <= node < n:
            raise ValueError(f"{name}={node!r} is outside range({n})")
    return arr


def reconstruct_path(next_hop, i, j):
    """Node list of a shortest ``i -> j`` path, or ``None`` if unreachable.

    ``next_hop`` is the second return value of :func:`floyd_warshall`.
    ``reconstruct_path(next_hop, i, i)`` is ``[i]``.
    """
    arr = _validate_pair(next_hop, i, j)
    if i == j:
        return [i]
    if arr[i, j] == -1:
        return None
    path = [i]
    cur = i
    for _ in range(arr.shape[0]):  # a simple path has at most n nodes
        cur = int(arr[cur, j])
        if cur == -1:
            return None
        path.append(cur)
        if cur == j:
            return path
    raise ValueError("next_hop contains a cycle; not from floyd_warshall()")


def shortest_path(dist, next_hop, i, j):
    """Convenience wrapper: ``(distance, path)`` for one pair.

    ``path`` is ``None`` and ``distance`` is ``math.inf`` when ``j`` is
    unreachable from ``i``.
    """
    arr = _validate_pair(next_hop, i, j)
    dist_arr = np.asarray(dist, dtype=float)
    if dist_arr.shape != arr.shape:
        raise ValueError("dist and next_hop must have the same shape")
    return float(dist_arr[i, j]), reconstruct_path(arr, i, j)

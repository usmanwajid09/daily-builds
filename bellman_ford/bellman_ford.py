"""Bellman-Ford shortest paths with negative edge weights.

Unlike Dijkstra, Bellman-Ford tolerates negative weights (currency
arbitrage checks, potentials in min-cost flow, graphs with rebates).
It relaxes every edge ``n - 1`` times -- the longest simple path has
at most ``n - 1`` edges -- then does one extra pass: if any edge can
still be relaxed, a negative cycle is reachable from the source and
shortest paths are undefined, so :class:`NegativeCycleError` is raised.

Nodes may be any hashable labels (ints, strings, tuples, ...).  Pass
``num_nodes`` to fix the node set to ``range(num_nodes)`` (so isolated
nodes appear in the result), or omit it and the nodes are inferred
from the edges plus the source.  Unreachable nodes get distance
``math.inf`` and predecessor ``None``.
"""

import math

__all__ = [
    "NegativeCycleError",
    "bellman_ford",
    "reconstruct_path",
    "shortest_path",
]


class NegativeCycleError(ValueError):
    """Raised when a negative-weight cycle is reachable from the source.

    ``cycle`` holds the nodes of one such cycle (first node repeated
    at the end) when it could be extracted, else an empty list.
    """

    def __init__(self, message="negative-weight cycle reachable from source",
                 cycle=None):
        super().__init__(message)
        self.cycle = list(cycle) if cycle else []


def _validate_edges(edges, num_nodes):
    if isinstance(edges, (str, bytes)) or edges is None:
        raise ValueError("edges must be an iterable of (u, v, weight) triples")
    try:
        edge_list = list(edges)
    except TypeError:
        raise ValueError(
            "edges must be an iterable of (u, v, weight) triples") from None
    checked = []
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
            try:
                hash(node)
            except TypeError:
                raise ValueError(f"edge {i}: node {node!r} is not hashable") \
                    from None
            if num_nodes is not None:
                if not isinstance(node, int) or isinstance(node, bool) \
                        or not 0 <= node < num_nodes:
                    raise ValueError(
                        f"edge {i}: node {node!r} is outside "
                        f"range({num_nodes})")
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(f"edge {i}: weight must be a number, got {w!r}")
        if not math.isfinite(w):
            raise ValueError(f"edge {i}: weight must be finite, got {w!r}")
        checked.append((u, v, float(w)))
    return checked


def _validate_num_nodes(num_nodes, source):
    if num_nodes is None:
        return
    if not isinstance(num_nodes, int) or isinstance(num_nodes, bool) \
            or num_nodes < 1:
        raise ValueError("num_nodes must be a positive integer")
    if not isinstance(source, int) or isinstance(source, bool) \
            or not 0 <= source < num_nodes:
        raise ValueError(f"source {source!r} is outside range({num_nodes})")


def _extract_cycle(start, predecessors, n):
    """Walk predecessors from a relaxable node to recover the cycle."""
    node = start
    for _ in range(n):  # stepping n times guarantees we are on the cycle
        node = predecessors.get(node)
        if node is None:
            return []
    cycle = [node]
    cur = predecessors.get(node)
    while cur is not None and cur != node:
        cycle.append(cur)
        cur = predecessors.get(cur)
    if cur != node:
        return []
    cycle.append(node)
    cycle.reverse()
    return cycle


def bellman_ford(edges, source, num_nodes=None):
    """Shortest distances from ``source`` over directed weighted edges.

    ``edges`` is an iterable of ``(u, v, weight)`` triples; weights may
    be negative but must be finite.  Returns ``(distances,
    predecessors)`` dicts keyed by node: ``distances[source] == 0.0``,
    unreachable nodes are ``math.inf`` with predecessor ``None``.

    Raises :class:`NegativeCycleError` (a ``ValueError``) if a
    negative cycle is reachable from ``source``; a negative cycle in
    a disconnected component does not affect the result.
    """
    _validate_num_nodes(num_nodes, source)
    try:
        hash(source)
    except TypeError:
        raise ValueError(f"source {source!r} is not hashable") from None
    edge_list = _validate_edges(edges, num_nodes)

    if num_nodes is not None:
        nodes = list(range(num_nodes))
    else:
        nodes = []
        seen = set()
        for node in [source] + [n for u, v, _ in edge_list for n in (u, v)]:
            if node not in seen:
                seen.add(node)
                nodes.append(node)

    distances = {node: math.inf for node in nodes}
    predecessors = {node: None for node in nodes}
    distances[source] = 0.0

    n = len(nodes)
    for _ in range(max(n - 1, 0)):
        updated = False
        for u, v, w in edge_list:
            if distances[u] != math.inf and distances[u] + w < distances[v]:
                distances[v] = distances[u] + w
                predecessors[v] = u
                updated = True
        if not updated:  # converged early; no need for remaining passes
            break

    for u, v, w in edge_list:
        if distances[u] != math.inf and distances[u] + w < distances[v]:
            predecessors[v] = u
            cycle = _extract_cycle(v, predecessors, n)
            detail = f": {' -> '.join(map(str, cycle))}" if cycle else ""
            raise NegativeCycleError(
                f"negative-weight cycle reachable from {source!r}{detail}",
                cycle=cycle)
    return distances, predecessors


def reconstruct_path(predecessors, source, target):
    """Node list from ``source`` to ``target``, or ``None`` if unreachable.

    ``predecessors`` is the second return value of :func:`bellman_ford`.
    ``reconstruct_path(pred, s, s)`` is ``[s]``.
    """
    if not isinstance(predecessors, dict):
        raise ValueError("predecessors must be a dict from bellman_ford()")
    if target not in predecessors:
        raise ValueError(f"target {target!r} is not in predecessors")
    if source not in predecessors:
        raise ValueError(f"source {source!r} is not in predecessors")
    if target == source:
        return [source]
    if predecessors[target] is None:
        return None
    path = [target]
    seen = {target}
    cur = target
    while cur != source:
        cur = predecessors.get(cur)
        if cur is None:
            return None
        if cur in seen:
            raise ValueError("predecessors contain a cycle; "
                             "not a valid shortest-path tree")
        seen.add(cur)
        path.append(cur)
    path.reverse()
    return path


def shortest_path(edges, source, target, num_nodes=None):
    """Convenience wrapper: ``(distance, path)`` from source to target.

    ``path`` is ``None`` and ``distance`` is ``math.inf`` when the
    target is unreachable.
    """
    distances, predecessors = bellman_ford(edges, source,
                                           num_nodes=num_nodes)
    if target not in distances:
        raise ValueError(f"target {target!r} is not a node in the graph")
    return distances[target], reconstruct_path(predecessors, source, target)

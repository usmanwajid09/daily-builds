"""Dijkstra shortest paths on weighted graphs (standard library only).

A graph is a dict mapping each node to its outgoing edges, either as a
dict ``{neighbour: weight}`` or as a list of ``(neighbour, weight)``
pairs.  Every neighbour must also be a key in the graph (use an empty
dict for sink nodes) and weights must be finite, non-negative numbers:
Dijkstra's algorithm is only correct under that condition, so negative
weights are rejected up front instead of silently giving wrong answers.
"""

import heapq
import math

__all__ = ["validate_graph", "build_graph", "dijkstra",
           "shortest_path", "reachable"]


def _check_weight(weight, node, neighbour):
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(
            f"weight of edge {node!r} -> {neighbour!r} must be a number, "
            f"got {weight!r}")
    if not math.isfinite(weight):
        raise ValueError(
            f"weight of edge {node!r} -> {neighbour!r} must be finite, "
            f"got {weight!r}")
    if weight < 0:
        raise ValueError(
            f"weight of edge {node!r} -> {neighbour!r} is negative "
            f"({weight}); Dijkstra requires non-negative weights")


def validate_graph(graph):
    """Return a normalised ``{node: {neighbour: float_weight}}`` copy.

    Raises ``ValueError`` for a non-dict/empty graph, malformed edge
    lists, duplicate edges, unknown neighbour nodes, and weights that
    are negative, non-numeric or non-finite.
    """
    if not isinstance(graph, dict):
        raise ValueError(f"graph must be a dict, got {type(graph).__name__}")
    if not graph:
        raise ValueError("graph must contain at least one node")
    normalised = {}
    for node, edges in graph.items():
        if isinstance(edges, dict):
            items = list(edges.items())
        elif isinstance(edges, (list, tuple)):
            items = []
            for edge in edges:
                if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                    raise ValueError(
                        f"edges of {node!r} must be (neighbour, weight) "
                        f"pairs, got {edge!r}")
                items.append(tuple(edge))
        else:
            raise ValueError(
                f"edges of {node!r} must be a dict or a list of "
                f"(neighbour, weight) pairs, got {type(edges).__name__}")
        neighbours = {}
        for neighbour, weight in items:
            try:
                hash(neighbour)
            except TypeError:
                raise ValueError(
                    f"neighbour {neighbour!r} of {node!r} is not hashable")
            if neighbour not in graph:
                raise ValueError(
                    f"unknown node {neighbour!r} referenced from {node!r}; "
                    f"add it to the graph (with {{}} if it has no edges)")
            if neighbour in neighbours:
                raise ValueError(
                    f"duplicate edge {node!r} -> {neighbour!r}")
            _check_weight(weight, node, neighbour)
            neighbours[neighbour] = float(weight)
        normalised[node] = neighbours
    return normalised


def build_graph(edges, undirected=False):
    """Build a graph dict from ``(source, target, weight)`` triples.

    With ``undirected=True`` every edge is added in both directions.
    Duplicate edges (in the same direction) raise ``ValueError``.
    """
    if not isinstance(edges, (list, tuple)) or not edges:
        raise ValueError("edges must be a non-empty list of "
                         "(source, target, weight) triples")
    graph = {}
    for edge in edges:
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ValueError(
                f"each edge must be a (source, target, weight) triple, "
                f"got {edge!r}")
        source, target, weight = edge
        pairs = [(source, target)]
        if undirected and source != target:
            pairs.append((target, source))
        for u, v in pairs:
            graph.setdefault(u, {})
            graph.setdefault(v, {})
            if v in graph[u]:
                raise ValueError(f"duplicate edge {u!r} -> {v!r}")
            graph[u][v] = weight
    return validate_graph(graph)


def _check_node(graph, node, role):
    try:
        known = node in graph
    except TypeError:
        known = False
    if not known:
        raise ValueError(f"unknown {role} node {node!r}")


def _run(graph, source):
    """Dijkstra from ``source``; returns (distances, predecessors)."""
    distances = {node: math.inf for node in graph}
    predecessors = {node: None for node in graph}
    distances[source] = 0.0
    # Counter breaks ties so nodes never need to be comparable.
    counter = 0
    heap = [(0.0, counter, source)]
    settled = set()
    while heap:
        dist, _, node = heapq.heappop(heap)
        if node in settled:
            continue
        settled.add(node)
        for neighbour, weight in graph[node].items():
            candidate = dist + weight
            if candidate < distances[neighbour]:
                distances[neighbour] = candidate
                predecessors[neighbour] = node
                counter += 1
                heapq.heappush(heap, (candidate, counter, neighbour))
    return distances, predecessors


def dijkstra(graph, source):
    """Shortest distance from ``source`` to every node.

    Unreachable nodes get ``math.inf``.  The source's own distance is 0.
    """
    graph = validate_graph(graph)
    _check_node(graph, source, "source")
    distances, _ = _run(graph, source)
    return distances


def shortest_path(graph, source, target):
    """Return ``(distance, path)`` for the cheapest source->target route.

    ``path`` includes both endpoints.  If ``target`` is unreachable the
    result is ``(math.inf, [])``; if source == target it is
    ``(0.0, [source])``.
    """
    graph = validate_graph(graph)
    _check_node(graph, source, "source")
    _check_node(graph, target, "target")
    distances, predecessors = _run(graph, source)
    if math.isinf(distances[target]):
        return math.inf, []
    path = [target]
    while path[-1] != source:
        path.append(predecessors[path[-1]])
    path.reverse()
    return distances[target], path


def reachable(graph, source):
    """Set of nodes reachable from ``source`` (including itself)."""
    return {node for node, dist in dijkstra(graph, source).items()
            if not math.isinf(dist)}

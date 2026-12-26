"""Prim's algorithm for a minimum spanning tree (MST).

Given an undirected, weighted graph, Prim's algorithm grows one tree:
start from a single node, repeatedly add the cheapest edge that leads
from a node already in the tree to a node outside it (a binary heap
keeps this at O(E log V)).  The result connects every node with the
smallest possible total weight -- the classic model for laying cable,
roads or pipelines between sites as cheaply as possible.

Nodes may be any hashable labels (ints, strings, tuples, ...).  Pass
``num_nodes`` to fix the node set to ``range(num_nodes)`` (so isolated
nodes are detected), or omit it and the nodes are inferred from the
edges.  :func:`prim_mst` requires a connected graph and raises
``ValueError`` otherwise; :func:`minimum_spanning_forest` instead
returns one tree per connected component.
"""

import heapq
import math

__all__ = ["prim_mst", "minimum_spanning_forest"]


def _validate(edges, num_nodes):
    if num_nodes is not None:
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, int):
            raise ValueError(f"num_nodes must be an int, got {num_nodes!r}")
        if num_nodes < 0:
            raise ValueError(f"num_nodes must be >= 0, got {num_nodes}")
    if edges is None or isinstance(edges, (str, bytes)):
        raise ValueError("edges must be an iterable of (u, v, weight) triples")
    try:
        edge_list = list(edges)
    except TypeError:
        raise ValueError(
            "edges must be an iterable of (u, v, weight) triples") from None
    adjacency = {}
    if num_nodes is not None:
        adjacency = {node: [] for node in range(num_nodes)}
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
            if num_nodes is not None and (
                    not isinstance(node, int) or isinstance(node, bool)
                    or not 0 <= node < num_nodes):
                raise ValueError(
                    f"edge {i}: node {node!r} is outside range({num_nodes})")
        if u == v:
            raise ValueError(f"edge {i}: self-loop on node {u!r} is not allowed")
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(f"edge {i}: weight must be a number, got {w!r}")
        if not math.isfinite(w):
            raise ValueError(f"edge {i}: weight must be finite, got {w!r}")
        adjacency.setdefault(u, []).append((v, float(w)))
        adjacency.setdefault(v, []).append((u, float(w)))
    return adjacency


def _grow_tree(adjacency, start, visited):
    """Prim-grow one tree from ``start``; return (weight, mst_edges)."""
    visited.add(start)
    heap = [(w, 0, start, nxt) for nxt, w in adjacency[start]]
    heapq.heapify(heap)
    counter = len(heap)
    total, chosen = 0.0, []
    while heap:
        weight, _, u, v = heapq.heappop(heap)
        if v in visited:
            continue
        visited.add(v)
        total += weight
        chosen.append((u, v, weight))
        for nxt, w in adjacency[v]:
            if nxt not in visited:
                counter += 1
                heapq.heappush(heap, (w, counter, v, nxt))
    return total, chosen


def minimum_spanning_forest(edges, num_nodes=None):
    """Return ``(total_weight, mst_edges, num_components)``.

    Works on disconnected graphs: each connected component gets its
    own minimum spanning tree.  ``mst_edges`` is a list of
    ``(u, v, weight)`` triples in the order Prim added them.
    """
    adjacency = _validate(edges, num_nodes)
    visited, total, chosen, components = set(), 0.0, [], 0
    for node in adjacency:
        if node not in visited:
            components += 1
            weight, tree = _grow_tree(adjacency, node, visited)
            total += weight
            chosen.extend(tree)
    return total, chosen, components


def prim_mst(edges, num_nodes=None, start=None):
    """Return ``(total_weight, mst_edges)`` for a connected graph.

    ``start`` optionally picks the node Prim grows from (the total
    weight is the same either way).  Raises ``ValueError`` if the
    graph is empty or disconnected -- use
    :func:`minimum_spanning_forest` for disconnected graphs.
    """
    adjacency = _validate(edges, num_nodes)
    if not adjacency:
        raise ValueError("graph has no nodes: pass edges or num_nodes >= 1")
    if start is None:
        start = next(iter(adjacency))
    else:
        try:
            hash(start)
        except TypeError:
            raise ValueError(f"start node {start!r} is not hashable") from None
        if start not in adjacency:
            raise ValueError(f"start node {start!r} is not in the graph")
    visited = set()
    total, chosen = _grow_tree(adjacency, start, visited)
    if len(visited) != len(adjacency):
        missing = [n for n in adjacency if n not in visited]
        raise ValueError(
            f"graph is disconnected: {len(missing)} node(s) unreachable "
            f"from {start!r} (e.g. {missing[0]!r}); "
            "use minimum_spanning_forest() instead")
    return total, chosen

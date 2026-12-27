"""Max flow via Edmonds-Karp (Ford-Fulkerson with BFS augmenting paths).

Builds a residual graph, augments along shortest paths until none remain,
and can extract a minimum s-t cut from the final residual graph.
"""
from __future__ import annotations
import math
from collections import deque


class _Edge:
    __slots__ = ("to", "rev", "cap")

    def __init__(self, to, rev, cap):
        self.to, self.rev, self.cap = to, rev, cap


class FordFulkerson:
    """Directed capacitated network on nodes 0..num_nodes-1."""

    def __init__(self, num_nodes):
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 2:
            raise ValueError("num_nodes must be an integer >= 2")
        self.num_nodes = num_nodes
        self._edges = []          # (u, v, capacity) as added
        self._flows = {}          # (u, v) -> flow, after a max_flow call
        self._residual = None

    def _check_node(self, node):
        if isinstance(node, bool) or not isinstance(node, int) or not 0 <= node < self.num_nodes:
            raise ValueError(f"node must be an integer in [0, {self.num_nodes})")

    def add_edge(self, u, v, capacity):
        self._check_node(u); self._check_node(v)
        if u == v:
            raise ValueError("self-loops are not allowed")
        if isinstance(capacity, bool) or not isinstance(capacity, (int, float)):
            raise ValueError("capacity must be a number")
        if not math.isfinite(capacity) or capacity < 0:
            raise ValueError("capacity must be finite and >= 0")
        self._edges.append((u, v, capacity))

    def _build_residual(self):
        graph = [[] for _ in range(self.num_nodes)]
        refs = []
        for u, v, cap in self._edges:
            fwd = _Edge(v, len(graph[v]), cap)
            rev = _Edge(u, len(graph[u]), 0)
            graph[u].append(fwd); graph[v].append(rev)
            refs.append((u, v, cap, fwd))
        return graph, refs

    def max_flow(self, source, sink):
        """Maximum flow value from source to sink (recomputed each call)."""
        self._check_node(source); self._check_node(sink)
        if source == sink:
            raise ValueError("source and sink must differ")
        graph, refs = self._build_residual()
        total = 0
        while True:
            parent = [None] * self.num_nodes
            parent[source] = (source, None)
            queue = deque([source])
            while queue and parent[sink] is None:
                u = queue.popleft()
                for edge in graph[u]:
                    if edge.cap > 0 and parent[edge.to] is None:
                        parent[edge.to] = (u, edge)
                        queue.append(edge.to)
            if parent[sink] is None:
                break
            bottleneck = math.inf
            node = sink
            while node != source:
                prev, edge = parent[node]
                bottleneck = min(bottleneck, edge.cap)
                node = prev
            node = sink
            while node != source:
                prev, edge = parent[node]
                edge.cap -= bottleneck
                graph[node][edge.rev].cap += bottleneck
                node = prev
            total += bottleneck
        self._residual = graph
        self._flows = {}
        for u, v, cap, fwd in refs:
            self._flows[(u, v)] = self._flows.get((u, v), 0) + (cap - fwd.cap)
        return total

    def flow_on_edge(self, u, v):
        """Flow on edge u->v from the most recent max_flow/min_cut call."""
        self._check_node(u); self._check_node(v)
        return self._flows.get((u, v), 0)

    def min_cut(self, source, sink):
        """Return (cut_capacity, reachable_set, cut_edges).

        reachable_set is the source side of a minimum cut; cut_edges lists
        the original (u, v, capacity) edges crossing from it to the rest.
        """
        value = self.max_flow(source, sink)
        reachable = {source}
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for edge in self._residual[u]:
                if edge.cap > 0 and edge.to not in reachable:
                    reachable.add(edge.to); queue.append(edge.to)
        cut_edges = [(u, v, c) for u, v, c in self._edges
                     if u in reachable and v not in reachable]
        return value, reachable, cut_edges


# Friendly alias
MaxFlow = FordFulkerson

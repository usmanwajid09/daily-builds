"""Kruskal's minimum spanning tree with union-find (path compression
+ union by size). Works on disconnected graphs too, returning a
minimum spanning forest and the number of connected components.
"""


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


def _validate(num_nodes, edges):
    if not isinstance(num_nodes, int) or isinstance(num_nodes, bool) or num_nodes <= 0:
        raise ValueError("num_nodes must be a positive integer")
    cleaned = []
    for e in edges:
        if len(e) != 3:
            raise ValueError("each edge must be (u, v, weight)")
        u, v, w = e
        if not (isinstance(u, int) and isinstance(v, int)):
            raise ValueError("edge endpoints must be integers")
        if not (0 <= u < num_nodes and 0 <= v < num_nodes):
            raise ValueError(f"edge endpoint out of range: {e}")
        if u == v:
            raise ValueError("self-loops are not allowed")
        if not isinstance(w, (int, float)) or isinstance(w, bool):
            raise ValueError("edge weight must be a number")
        cleaned.append((u, v, w))
    return cleaned


def kruskal_mst(num_nodes, edges):
    """Return (mst_edges, total_weight, components).

    mst_edges are (u, v, weight) in the order Kruskal accepted them
    (non-decreasing weight). For a connected graph it has
    num_nodes - 1 edges and components == 1; otherwise it is a
    minimum spanning forest.
    """
    edges = _validate(num_nodes, edges)
    uf = _UnionFind(num_nodes)
    mst, total = [], 0
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        if uf.union(u, v):
            mst.append((u, v, w))
            total += w
            if len(mst) == num_nodes - 1:
                break
    components = len({uf.find(i) for i in range(num_nodes)})
    return mst, total, components


def mst_weight(num_nodes, edges):
    """Total weight of the minimum spanning tree/forest."""
    return kruskal_mst(num_nodes, edges)[1]

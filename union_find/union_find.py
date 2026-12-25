"""Disjoint-set union (union-find) with path compression.

Tracks a partition of elements into disjoint groups and answers
"are these two in the same group?" in near-constant amortised time —
the workhorse behind Kruskal's minimum spanning tree, connected
components in graphs/images, and equivalence-class bookkeeping.

Implementation: each element points to a parent; roots represent
groups.  ``find`` walks to the root and then flattens the path
(path compression), and ``union`` attaches the smaller tree under
the larger (union by size), which together give the classic
inverse-Ackermann bound.  Elements may be any hashable objects and
can be added at construction or later with ``add`` / ``add_many``.

Unknown elements raise ``KeyError`` (like a dict lookup) and
unhashable elements raise ``TypeError``; nothing is auto-created by
``find``/``union``, so typos surface instead of silently growing
the structure.
"""

from __future__ import annotations

__all__ = ["UnionFind"]


class UnionFind:
    """Disjoint sets over arbitrary hashable elements."""

    def __init__(self, elements=None):
        self._parent = {}
        self._size = {}      # root -> number of elements in its tree
        self._order = []     # insertion order, for stable iteration
        self._components = 0
        if elements is not None:
            self.add_many(elements)

    # -- validation --------------------------------------------------
    @staticmethod
    def _check_hashable(element):
        try:
            hash(element)
        except TypeError as exc:
            raise TypeError(
                f"element must be hashable, got {element!r}") from exc
        return element

    def _require(self, element):
        self._check_hashable(element)
        if element not in self._parent:
            raise KeyError(f"unknown element: {element!r}")
        return element

    # -- building ----------------------------------------------------
    def add(self, element):
        """Add ``element`` as its own group.  True if it was new."""
        self._check_hashable(element)
        if element in self._parent:
            return False
        self._parent[element] = element
        self._size[element] = 1
        self._order.append(element)
        self._components += 1
        return True

    def add_many(self, elements):
        """Add every element in ``elements``; returns how many were new."""
        try:
            iterator = iter(elements)
        except TypeError as exc:
            raise TypeError(
                f"elements must be iterable, got {elements!r}") from exc
        return sum(1 for element in iterator if self.add(element))

    @classmethod
    def from_pairs(cls, pairs):
        """Build from an iterable of pairs, unioning each pair.

        Elements are added automatically, so ``from_pairs([(1, 2),
        (2, 3)])`` yields one group ``{1, 2, 3}``.
        """
        uf = cls()
        try:
            iterator = iter(pairs)
        except TypeError as exc:
            raise TypeError(f"pairs must be iterable, got {pairs!r}") from exc
        for pair in iterator:
            try:
                a, b = pair
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"each pair must contain exactly two elements, "
                    f"got {pair!r}") from exc
            uf.add(a)
            uf.add(b)
            uf.union(a, b)
        return uf

    # -- core operations ---------------------------------------------
    def find(self, element):
        """Return the root (representative) of ``element``'s group."""
        self._require(element)
        root = element
        while self._parent[root] != root:
            root = self._parent[root]
        # Path compression: point every node on the walk at the root.
        node = element
        while self._parent[node] != root:
            self._parent[node], node = root, self._parent[node]
        return root

    def union(self, a, b):
        """Merge the groups of ``a`` and ``b``.

        Returns True if two different groups were merged, False if
        they were already in the same group.
        """
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return False
        # Union by size: smaller tree goes under the larger root.
        if self._size[root_a] < self._size[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]
        del self._size[root_b]
        self._components -= 1
        return True

    def connected(self, a, b):
        """True if ``a`` and ``b`` are in the same group."""
        return self.find(a) == self.find(b)

    # -- queries -----------------------------------------------------
    def component(self, element):
        """The set of elements in ``element``'s group (a fresh copy)."""
        root = self.find(element)
        return {e for e in self._order if self.find(e) == root}

    def components(self):
        """All groups as a list of sets, ordered by first-seen element."""
        groups = {}
        for element in self._order:
            groups.setdefault(self.find(element), set()).add(element)
        return list(groups.values())

    def size(self, element):
        """Number of elements in ``element``'s group."""
        return self._size[self.find(element)]

    def component_count(self):
        """Number of disjoint groups currently tracked."""
        return self._components

    def __contains__(self, element):
        try:
            return element in self._parent
        except TypeError:  # unhashable: simply not contained
            return False

    def __len__(self):
        return len(self._order)

    def __iter__(self):
        return iter(list(self._order))

    def __repr__(self):
        return (f"UnionFind({len(self)} elements, "
                f"{self._components} components)")

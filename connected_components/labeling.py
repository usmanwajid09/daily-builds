"""Two-pass connected-components labelling with union-find.

Supports 4- and 8-connectivity. The first pass assigns provisional
labels and records equivalences; the second pass resolves them to
final labels. :func:`component_stats` reports area, centroid and
bounding box for every component.
"""

import numpy as np

__all__ = ["label_components", "component_stats"]


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def new_label(self):
        label = len(self.parent) + 1
        self.parent[label] = label
        return label


def _validate_binary(binary):
    arr = np.asarray(binary)
    if arr.ndim != 2:
        raise ValueError("expected a 2D binary image, got shape %s" % (arr.shape,))
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == bool:
        return arr
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating):
        if not np.isin(arr, [0, 1]).all():
            raise ValueError("binary image may only contain 0 and 1")
        return arr.astype(bool)
    raise ValueError("binary image must be bool or 0/1 numeric, got %s" % arr.dtype)


def label_components(binary, connectivity=8):
    """Label connected foreground components.

    Returns ``(labels, n_components)`` where ``labels`` is an int array
    (0 = background, 1..n = components) and ``n_components`` is the
    number of components found. ``connectivity`` must be 4 or 8.
    """
    img = _validate_binary(binary)
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8, got %r" % (connectivity,))
    h, w = img.shape
    provisional = np.zeros((h, w), dtype=np.int64)
    uf = _UnionFind()
    # Neighbours already visited: up-left, up, up-right (8-conn) / up, left (4-conn).
    if connectivity == 8:
        offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1))
    else:
        offsets = ((-1, 0), (0, -1))
    for y in range(h):
        for x in range(w):
            if not img[y, x]:
                continue
            neighbour_labels = [provisional[y + dy, x + dx]
                                for dy, dx in offsets
                                if 0 <= y + dy < h and 0 <= x + dx < w
                                and provisional[y + dy, x + dx] > 0]
            if not neighbour_labels:
                provisional[y, x] = uf.new_label()
            else:
                smallest = min(neighbour_labels)
                provisional[y, x] = smallest
                for other in neighbour_labels:
                    if other != smallest:
                        uf.union(smallest, other)
    # Second pass: resolve equivalences and relabel 1..n contiguously.
    roots = {}
    labels = np.zeros((h, w), dtype=np.int64)
    n = 0
    for y in range(h):
        for x in range(w):
            p = provisional[y, x]
            if p == 0:
                continue
            root = uf.find(p)
            if root not in roots:
                n += 1
                roots[root] = n
            labels[y, x] = roots[root]
    return labels, n


def component_stats(labels, n_components):
    """Per-component stats: area, centroid (y, x) and bbox (x0, y0, x1, y1).

    Returns a list of dicts, one per component, ordered by label.
    Bbox uses exclusive upper bounds.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError("labels must be 2D, got shape %s" % (labels.shape,))
    if not isinstance(n_components, (int, np.integer)) or n_components < 0:
        raise ValueError("n_components must be a non-negative integer, got %r"
                         % (n_components,))
    stats = []
    for label in range(1, n_components + 1):
        ys, xs = np.nonzero(labels == label)
        if len(ys) == 0:
            raise ValueError("label %d has no pixels" % label)
        stats.append({
            "label": label,
            "area": int(len(ys)),
            "centroid": (float(ys.mean()), float(xs.mean())),
            "bbox": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
        })
    return stats

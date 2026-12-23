"""Segment tree for range sum/min/max queries with lazy range adds.

Supports point updates (set a value), range add (lazy propagation), and
range sum, minimum and maximum queries, all in O(log n). Ranges are
inclusive on both ends: ``range_sum(1, 3)`` covers indices 1, 2 and 3.
"""


def _validate_number(value, name="value"):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return value


class SegmentTree:
    """Range-query segment tree over a fixed-length numeric array."""

    def __init__(self, values):
        if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
            raise TypeError("values must be an iterable of numbers")
        self._values = [_validate_number(v) for v in values]
        if not self._values:
            raise ValueError("values must not be empty")
        self._n = len(self._values)
        size = 4 * self._n
        self._sum = [0] * size
        self._min = [0] * size
        self._max = [0] * size
        self._lazy = [0] * size
        self._build(1, 0, self._n - 1)

    def __len__(self):
        return self._n

    # -- internal helpers -------------------------------------------------
    def _build(self, node, lo, hi):
        if lo == hi:
            self._sum[node] = self._min[node] = self._max[node] = self._values[lo]
            return
        mid = (lo + hi) // 2
        self._build(node * 2, lo, mid)
        self._build(node * 2 + 1, mid + 1, hi)
        self._pull(node)

    def _pull(self, node):
        self._sum[node] = self._sum[node * 2] + self._sum[node * 2 + 1]
        self._min[node] = min(self._min[node * 2], self._min[node * 2 + 1])
        self._max[node] = max(self._max[node * 2], self._max[node * 2 + 1])

    def _apply(self, node, lo, hi, delta):
        self._sum[node] += delta * (hi - lo + 1)
        self._min[node] += delta
        self._max[node] += delta
        self._lazy[node] += delta

    def _push(self, node, lo, hi):
        if self._lazy[node] and lo != hi:
            mid = (lo + hi) // 2
            self._apply(node * 2, lo, mid, self._lazy[node])
            self._apply(node * 2 + 1, mid + 1, hi, self._lazy[node])
        self._lazy[node] = 0

    def _check_index(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("index must be an integer")
        if not 0 <= index < self._n:
            raise IndexError(f"index {index} out of range for length {self._n}")

    def _check_range(self, left, right):
        self._check_index(left)
        self._check_index(right)
        if left > right:
            raise ValueError(f"left ({left}) must not exceed right ({right})")

    # -- updates ----------------------------------------------------------
    def point_update(self, index, value):
        """Set the element at ``index`` to ``value``."""
        self._check_index(index)
        _validate_number(value)
        self._set(1, 0, self._n - 1, index, value)

    def _set(self, node, lo, hi, index, value):
        if lo == hi:
            self._sum[node] = self._min[node] = self._max[node] = value
            self._lazy[node] = 0
            return
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        if index <= mid:
            self._set(node * 2, lo, mid, index, value)
        else:
            self._set(node * 2 + 1, mid + 1, hi, index, value)
        self._pull(node)

    def range_add(self, left, right, delta):
        """Add ``delta`` to every element in ``[left, right]`` (lazy)."""
        self._check_range(left, right)
        _validate_number(delta, "delta")
        self._add(1, 0, self._n - 1, left, right, delta)

    def _add(self, node, lo, hi, left, right, delta):
        if left <= lo and hi <= right:
            self._apply(node, lo, hi, delta)
            return
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        if left <= mid:
            self._add(node * 2, lo, mid, left, right, delta)
        if right > mid:
            self._add(node * 2 + 1, mid + 1, hi, left, right, delta)
        self._pull(node)

    # -- queries ----------------------------------------------------------
    def _query(self, node, lo, hi, left, right, kind):
        if left <= lo and hi <= right:
            return {"sum": self._sum, "min": self._min, "max": self._max}[kind][node]
        self._push(node, lo, hi)
        mid = (lo + hi) // 2
        parts = []
        if left <= mid:
            parts.append(self._query(node * 2, lo, mid, left, right, kind))
        if right > mid:
            parts.append(self._query(node * 2 + 1, mid + 1, hi, left, right, kind))
        if kind == "sum":
            return sum(parts)
        return min(parts) if kind == "min" else max(parts)

    def range_sum(self, left, right):
        """Sum of elements in ``[left, right]`` (inclusive)."""
        self._check_range(left, right)
        return self._query(1, 0, self._n - 1, left, right, "sum")

    def range_min(self, left, right):
        """Minimum element in ``[left, right]`` (inclusive)."""
        self._check_range(left, right)
        return self._query(1, 0, self._n - 1, left, right, "min")

    def range_max(self, left, right):
        """Maximum element in ``[left, right]`` (inclusive)."""
        self._check_range(left, right)
        return self._query(1, 0, self._n - 1, left, right, "max")

    def to_list(self):
        """Return the current array contents as a list."""
        return [self.range_sum(i, i) for i in range(self._n)]

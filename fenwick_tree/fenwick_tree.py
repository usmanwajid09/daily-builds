"""Fenwick tree (binary indexed tree) for dynamic prefix sums.

A Fenwick tree stores an array so that point updates and prefix sums
both cost O(log n): cell ``i`` (1-based internally) holds the sum of
the ``lowbit(i) = i & -i`` values ending at ``i``.  That makes it the
classic structure for frequency tables, order statistics and
inversion counting.

Indices here are 0-based and ranges inclusive, Python-style.
``find_kth(k)`` returns the smallest index whose prefix sum reaches
``k`` (``k`` is 1-based: ``find_kth(1)`` is the first non-zero slot);
it needs non-negative values, which is checked.  Bad indices, sizes
or non-finite values raise ``ValueError``.
"""

from __future__ import annotations

import math

__all__ = ["FenwickTree"]


def _validate_index(index, size, name="index"):
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"{name} must be an integer, got {index!r}")
    if not 0 <= index < size:
        raise ValueError(
            f"{name} {index} out of range for size {size} "
            f"(valid 0..{size - 1})")
    return index


def _validate_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


class FenwickTree:
    """Fenwick tree over ``size`` slots, or built from initial values.

    >>> tree = FenwickTree([1, 2, 3, 4])
    >>> tree.prefix_sum(2), tree.range_sum(1, 3), tree.total()
    (6, 9, 10)
    >>> tree.add(0, 5); tree.find_kth(7)
    1
    """

    def __init__(self, size_or_values):
        if isinstance(size_or_values, bool):
            raise ValueError(
                f"size must be a positive integer or a list of values, "
                f"got {size_or_values!r}")
        if isinstance(size_or_values, int):
            if size_or_values < 1:
                raise ValueError(
                    f"size must be at least 1, got {size_or_values}")
            self._values = [0] * size_or_values
        else:
            if isinstance(size_or_values, (str, bytes)):
                raise ValueError(
                    "values must be an iterable of numbers, "
                    f"got {size_or_values!r}")
            try:
                values = list(size_or_values)
            except TypeError:
                raise ValueError(
                    "expected a positive integer size or an iterable of "
                    f"values, got {size_or_values!r}") from None
            if not values:
                raise ValueError("values must not be empty")
            self._values = [_validate_number(v, f"values[{i}]")
                            for i, v in enumerate(values)]
        self._n = len(self._values)
        # O(n) build: seed each cell, then push it into its parent range.
        self._tree = [0] * (self._n + 1)
        for i, value in enumerate(self._values, start=1):
            self._tree[i] += value
            parent = i + (i & -i)
            if parent <= self._n:
                self._tree[parent] += self._tree[i]

    def __len__(self):
        return self._n

    def __repr__(self):
        return f"FenwickTree({self._values!r})"

    def __getitem__(self, index):
        return self._values[_validate_index(index, self._n)]

    def to_list(self):
        """Current point values as a plain list (a copy)."""
        return list(self._values)

    def add(self, index, delta):
        """Add ``delta`` to the value at ``index``. O(log n)."""
        index = _validate_index(index, self._n)
        delta = _validate_number(delta, "delta")
        self._values[index] += delta
        i = index + 1
        while i <= self._n:
            self._tree[i] += delta
            i += i & -i

    # ``update`` reads naturally for frequency-table users.
    update = add

    def set(self, index, value):
        """Set the value at ``index`` to ``value`` (via a delta add)."""
        index = _validate_index(index, self._n)
        value = _validate_number(value, "value")
        self.add(index, value - self._values[index])

    def prefix_sum(self, index):
        """Sum of values ``[0..index]`` inclusive. O(log n)."""
        index = _validate_index(index, self._n)
        total = 0
        i = index + 1
        while i > 0:
            total += self._tree[i]
            i -= i & -i
        return total

    def range_sum(self, left, right):
        """Sum of values ``[left..right]`` inclusive. O(log n)."""
        left = _validate_index(left, self._n, "left")
        right = _validate_index(right, self._n, "right")
        if left > right:
            raise ValueError(
                f"left ({left}) must not exceed right ({right})")
        if left == 0:
            return self.prefix_sum(right)
        return self.prefix_sum(right) - self.prefix_sum(left - 1)

    def total(self):
        """Sum of all values."""
        return self.prefix_sum(self._n - 1)

    def find_kth(self, k):
        """Smallest index whose prefix sum is >= ``k`` (k is 1-based).

        Requires all values to be non-negative (a frequency table);
        raises ``ValueError`` otherwise, or if ``k`` is outside
        ``1..total``.  Binary lifting on the tree: O(log n).
        """
        k = _validate_number(k, "k")
        if k <= 0:
            raise ValueError(f"k must be positive (1-based), got {k}")
        if any(v < 0 for v in self._values):
            raise ValueError(
                "find_kth requires non-negative values (frequencies); "
                "this tree holds negative values")
        total = self.total()
        if k > total:
            raise ValueError(
                f"k={k} exceeds the total sum {total}; no such element")
        idx = 0  # 1-based position with prefix sum < original k
        bit = 1 << (self._n.bit_length())  # highest power of two > n
        while bit:
            candidate = idx + bit
            if candidate <= self._n and self._tree[candidate] < k:
                idx = candidate
                k -= self._tree[candidate]
            bit >>= 1
        return idx  # 0-based: idx (1-based count) is the next slot

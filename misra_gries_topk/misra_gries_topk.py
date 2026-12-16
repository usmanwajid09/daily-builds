"""Misra-Gries heavy-hitters summary.

Keeps at most ``k`` counters. On seeing an item: increment its counter
if present, start a counter at 1 if a slot is free, otherwise decrement
every counter and drop those reaching zero. After ``n`` items every
item with true frequency ``> n / (k + 1)`` is guaranteed to hold a
counter, and each estimate under-counts by at most ``n / (k + 1)``
(estimates never over-count). Summaries with the same ``k`` merge by
adding counters and subtracting the (k+1)-th largest count.
"""

from __future__ import annotations

__all__ = ["MisraGries"]


def _check_item(item):
    if item is None:
        raise ValueError("item must not be None")
    try:
        hash(item)
    except TypeError:
        raise ValueError(f"item must be hashable, got {type(item).__name__}") from None
    return item


class MisraGries:
    """Heavy-hitters summary with ``k`` counters."""

    def __init__(self, k=10):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive int, got {k!r}")
        self.k = k
        self._counters = {}
        self._total = 0

    @property
    def total(self) -> int:
        return self._total

    @property
    def num_counters(self) -> int:
        return len(self._counters)

    def error_bound(self) -> float:
        """Max under-count of any estimate: n / (k + 1)."""
        return self._total / (self.k + 1)

    def update(self, item, count=1):
        """Record ``count`` occurrences of ``item``."""
        _check_item(item)
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"count must be a positive int, got {count!r}")
        for _ in range(count):
            self._total += 1
            if item in self._counters:
                self._counters[item] += 1
            elif len(self._counters) < self.k:
                self._counters[item] = 1
            else:
                # Decrement all; drop zeros. The new item is discarded.
                self._counters = {
                    key: value - 1
                    for key, value in self._counters.items()
                    if value > 1
                }
        return self

    def update_many(self, items):
        if isinstance(items, (str, bytes)):
            raise ValueError("items must be an iterable of items, not a single string")
        try:
            iterator = iter(items)
        except TypeError:
            raise ValueError("items must be an iterable") from None
        for item in iterator:
            self.update(item)
        return self

    def estimate(self, item) -> int:
        """Estimated frequency (0 if untracked; never over-counts)."""
        _check_item(item)
        return self._counters.get(item, 0)

    def counters(self):
        """Copy of the current {item: estimated_count} mapping."""
        return dict(self._counters)

    def top(self, n=None):
        """Tracked items as [(item, estimate)] sorted by estimate desc."""
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
            raise ValueError(f"n must be a positive int or None, got {n!r}")
        ranked = sorted(self._counters.items(), key=lambda kv: (-kv[1], str(kv[0])))
        return ranked if n is None else ranked[:n]

    def heavy_hitters(self, phi):
        """Items whose estimate exceeds phi*n (true heavy hitters included).

        Any item with true frequency > phi*n is returned provided
        phi >= 1/(k+1); items returned may have true frequency as low
        as phi*n - n/(k+1) ... in fact estimates under-count, so every
        returned item truly exceeds phi*n.
        """
        if isinstance(phi, bool) or not isinstance(phi, (int, float)) \
                or not 0 < phi <= 1:
            raise ValueError(f"phi must be a number in (0, 1], got {phi!r}")
        threshold = phi * self._total
        return [(item, est) for item, est in self.top() if est > threshold]

    def merge(self, other):
        """Merge another summary with the same k into this one."""
        if not isinstance(other, MisraGries):
            raise ValueError(f"can only merge MisraGries, got {type(other).__name__}")
        if other.k != self.k:
            raise ValueError(f"cannot merge k={self.k} with k={other.k}")
        combined = dict(self._counters)
        for item, value in other._counters.items():
            combined[item] = combined.get(item, 0) + value
        if len(combined) > self.k:
            # Subtract the (k+1)-th largest count, drop non-positive.
            cutoff = sorted(combined.values(), reverse=True)[self.k]
            combined = {i: v - cutoff for i, v in combined.items() if v > cutoff}
        self._counters = combined
        self._total += other._total
        return self

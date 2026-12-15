"""Space-Saving heavy-hitters summary (Metwally et al.).

Tracks the most frequent items in a stream with a fixed number of
counters.  When a new item arrives and all counters are taken, it
evicts the smallest counter and inherits its count (recorded as the
new item's error bound).  Guarantees: any item whose true frequency
exceeds ``total / capacity`` is tracked, and every estimate overstates
the true count by at most its reported error.
"""

import math


class SpaceSaving:
    """Fixed-memory top-k / heavy-hitters tracker.

    Parameters
    ----------
    capacity : int
        Number of counters kept.  Larger capacity = smaller errors.
        Must be positive.
    """

    def __init__(self, capacity=100):
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ValueError("capacity must be an integer")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._counters = {}  # item -> [estimate, error]
        self._total = 0

    # ------------------------------------------------------------------ add
    def add(self, item, count=1):
        """Record ``count`` occurrences of a hashable ``item``."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError("count must be an integer")
        if count <= 0:
            raise ValueError("count must be positive")
        try:
            hash(item)
        except TypeError:
            raise ValueError("item must be hashable") from None
        self._total += count
        entry = self._counters.get(item)
        if entry is not None:
            entry[0] += count
        elif len(self._counters) < self.capacity:
            self._counters[item] = [count, 0]
        else:
            # Evict the smallest counter (ties: largest str() for
            # determinism); the newcomer inherits its count as error.
            victim, (victim_count, _) = min(
                self._counters.items(), key=lambda kv: (kv[1][0], _sort_key(kv[0]))
            )
            del self._counters[victim]
            self._counters[item] = [victim_count + count, victim_count]
        return self

    def add_many(self, items):
        """Record every item from an iterable."""
        try:
            iterator = iter(items)
        except TypeError:
            raise ValueError("items must be an iterable") from None
        for item in iterator:
            self.add(item)
        return self

    def merge(self, other):
        """Merge another SpaceSaving summary into this one (in place).

        Estimates and errors for shared items add up; if the union
        exceeds this capacity, the smallest counters are dropped and
        their estimates are folded into the survivors' error bounds.
        """
        if not isinstance(other, SpaceSaving):
            raise ValueError("can only merge another SpaceSaving")
        for item, (estimate, error) in other._counters.items():
            entry = self._counters.get(item)
            if entry is None:
                self._counters[item] = [estimate, error]
            else:
                entry[0] += estimate
                entry[1] += error
        self._total += other._total
        if len(self._counters) > self.capacity:
            ranked = sorted(
                self._counters.items(),
                key=lambda kv: (-kv[1][0], _sort_key(kv[0])),
            )
            kept, dropped = ranked[: self.capacity], ranked[self.capacity :]
            dropped_max = max(estimate for _, (estimate, _) in dropped)
            self._counters = {
                item: [estimate, error + dropped_max]
                for item, (estimate, error) in kept
            }
        return self

    # ---------------------------------------------------------------- query
    @property
    def total(self):
        """Total number of occurrences recorded."""
        return self._total

    def __len__(self):
        """Number of items currently tracked (<= capacity)."""
        return len(self._counters)

    def __contains__(self, item):
        try:
            return item in self._counters
        except TypeError:
            return False

    @property
    def counters(self):
        """Copy of tracked counters: ``{item: (estimate, error)}``."""
        return {item: (est, err) for item, (est, err) in self._counters.items()}

    @property
    def max_error(self):
        """Worst-case overestimate bound: ``total / capacity``."""
        return self._total / self.capacity if self.capacity else math.inf

    def estimate(self, item):
        """Return ``(estimate, error)`` for ``item``.

        Untracked items return ``(0, min_counter)``: their true count
        cannot exceed the smallest tracked counter.
        """
        try:
            entry = self._counters.get(item)
        except TypeError:
            raise ValueError("item must be hashable") from None
        if entry is not None:
            return entry[0], entry[1]
        if len(self._counters) < self.capacity or not self._counters:
            return 0, 0
        return 0, min(est for est, _ in self._counters.values())

    def top_k(self, k=None):
        """Return the ``k`` heaviest tracked items.

        Each entry is ``(item, estimate, error)`` sorted by estimate
        descending (ties broken deterministically); the true count
        lies in ``[estimate - error, estimate]``.  ``k=None`` returns
        every tracked item.
        """
        if k is not None:
            if isinstance(k, bool) or not isinstance(k, int):
                raise ValueError("k must be an integer")
            if k <= 0:
                raise ValueError("k must be positive")
        ranked = sorted(
            self._counters.items(), key=lambda kv: (-kv[1][0], _sort_key(kv[0]))
        )
        if k is not None:
            ranked = ranked[:k]
        return [(item, est, err) for item, (est, err) in ranked]

    def heavy_hitters(self, phi):
        """Items estimated to exceed fraction ``phi`` of the stream."""
        if isinstance(phi, bool) or not isinstance(phi, (int, float)):
            raise ValueError("phi must be a real number")
        if not math.isfinite(phi) or not 0 < phi < 1:
            raise ValueError("phi must be between 0 and 1 (exclusive)")
        threshold = phi * self._total
        return [entry for entry in self.top_k() if entry[1] - entry[2] > threshold]


def _sort_key(item):
    """Deterministic tie-break key that works across item types."""
    return (type(item).__name__, str(item))

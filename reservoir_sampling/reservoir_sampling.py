"""Reservoir sampling: a uniform random sample of a stream, one pass.

``ReservoirSampler`` (Algorithm R) keeps ``k`` items from a stream of
unknown length so that after ``n`` items every seen item is in the
reservoir with probability exactly ``k / n`` -- without storing the
stream. ``WeightedReservoirSampler`` (A-Res) biases inclusion by
per-item weights using keys ``u ** (1 / weight)`` and keeping the
``k`` largest keys.
"""

import heapq
import math
import random


def _check_k(k):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    return k


def _check_item(item):
    if item is None:
        raise ValueError("item must not be None")
    return item


class ReservoirSampler:
    """Uniform sample of up to ``k`` items from a stream (Algorithm R)."""

    def __init__(self, k, seed=None):
        self.k = _check_k(k)
        self._rng = random.Random(seed)
        self._reservoir = []
        self._seen = 0

    @property
    def seen(self):
        """Number of items offered so far."""
        return self._seen

    @property
    def is_full(self):
        return len(self._reservoir) >= self.k

    @property
    def sample(self):
        """A copy of the current reservoir (order is slot order)."""
        return list(self._reservoir)

    def add(self, item):
        """Offer one item; returns True if it entered the reservoir."""
        _check_item(item)
        self._seen += 1
        if len(self._reservoir) < self.k:
            self._reservoir.append(item)
            return True
        # The n-th item (n > k) is kept with probability k / n by
        # picking a uniform slot in [0, n) and keeping it if < k.
        slot = self._rng.randrange(self._seen)
        if slot < self.k:
            self._reservoir[slot] = item
            return True
        return False

    def add_many(self, items):
        """Offer every item from an iterable; returns self."""
        if items is None or isinstance(items, (str, bytes)):
            raise ValueError(
                "items must be an iterable of items, not a string/bytes/None")
        for item in items:
            self.add(item)
        return self

    def clear(self):
        self._reservoir = []
        self._seen = 0

    def __len__(self):
        return len(self._reservoir)

    def __repr__(self):
        return (f"ReservoirSampler(k={self.k}, seen={self._seen}, "
                f"sample={self._reservoir!r})")


class WeightedReservoirSampler:
    """Weighted sample of up to ``k`` items from a stream (A-Res)."""

    def __init__(self, k, seed=None):
        self.k = _check_k(k)
        self._rng = random.Random(seed)
        self._heap = []  # (key, tiebreak, item), smallest key on top
        self._seen = 0
        self._counter = 0

    @property
    def seen(self):
        return self._seen

    @property
    def is_full(self):
        return len(self._heap) >= self.k

    @property
    def sample(self):
        """Current reservoir, heaviest-key first."""
        return [item for _, _, item in
                sorted(self._heap, key=lambda e: e[0], reverse=True)]

    def add(self, item, weight=1.0):
        """Offer one item with a positive ``weight``.

        Returns True if it is currently in the reservoir. Higher weight
        means proportionally higher inclusion probability.
        """
        _check_item(item)
        if (isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight <= 0):
            raise ValueError(
                f"weight must be a positive finite number, got {weight!r}")
        self._seen += 1
        self._counter += 1
        key = self._rng.random() ** (1.0 / weight)
        entry = (key, self._counter, item)
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, entry)
            return True
        if key > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)
            return True
        return False

    def add_many(self, weighted_items):
        """Offer ``(item, weight)`` pairs from an iterable; returns self."""
        if weighted_items is None or isinstance(weighted_items, (str, bytes)):
            raise ValueError(
                "weighted_items must be an iterable of (item, weight) pairs")
        for pair in weighted_items:
            try:
                item, weight = pair
            except (TypeError, ValueError):
                raise ValueError(
                    f"each entry must be an (item, weight) pair, got {pair!r}"
                ) from None
            self.add(item, weight)
        return self

    def clear(self):
        self._heap = []
        self._seen = 0

    def __len__(self):
        return len(self._heap)

    def __repr__(self):
        return (f"WeightedReservoirSampler(k={self.k}, seen={self._seen}, "
                f"sample={self.sample!r})")


def reservoir_sample(items, k, seed=None):
    """Uniform sample of ``k`` items from any iterable, in one pass."""
    sampler = ReservoirSampler(k, seed=seed)
    sampler.add_many(items)
    return sampler.sample

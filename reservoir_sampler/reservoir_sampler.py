"""Reservoir sampling over a stream of unknown length.

Keeps a uniform random sample of ``k`` items from everything seen so
far, in O(k) memory, without knowing the stream length in advance:

- Unweighted mode uses classic Algorithm R.
- Weighted mode uses A-Res (Efraimidis & Spirakis): each item gets a
  key ``u ** (1 / weight)`` and the ``k`` largest keys are kept, so
  heavier items are proportionally more likely to be sampled.
"""

import heapq
import math
import random


class ReservoirSampler:
    """Maintain a random sample of up to ``k`` items from a stream.

    Parameters
    ----------
    k : int
        Reservoir capacity (sample size).  Must be positive.
    seed : optional
        Seed for the internal RNG, for reproducible samples.
    weighted : bool
        If True, use weighted A-Res sampling with per-item weights.
    """

    def __init__(self, k, seed=None, weighted=False):
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be positive")
        if not isinstance(weighted, bool):
            raise ValueError("weighted must be a boolean")
        self.k = k
        self.weighted = weighted
        self._rng = random.Random(seed)
        self._seen = 0
        self._reservoir = []  # unweighted: items; weighted: heap of (key, seq, item)
        self._seq = 0

    # ------------------------------------------------------------------ add
    def add(self, item, weight=1.0):
        """Offer one stream item to the reservoir."""
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("weight must be a real number")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("weight must be positive and finite")
        self._seen += 1
        if self.weighted:
            # A-Res key: larger weight -> key biased towards 1.
            key = self._rng.random() ** (1.0 / float(weight))
            entry = (key, self._seq, item)
            self._seq += 1
            if len(self._reservoir) < self.k:
                heapq.heappush(self._reservoir, entry)
            elif key > self._reservoir[0][0]:
                heapq.heapreplace(self._reservoir, entry)
        else:
            if len(self._reservoir) < self.k:
                self._reservoir.append(item)
            else:
                # Algorithm R: keep the i-th item (1-based) with prob. k/i.
                j = self._rng.randint(0, self._seen - 1)
                if j < self.k:
                    self._reservoir[j] = item
        return self

    def add_many(self, items):
        """Offer every item from an iterable (unweighted)."""
        try:
            iterator = iter(items)
        except TypeError:
            raise ValueError("items must be an iterable") from None
        for item in iterator:
            self.add(item)
        return self

    # ---------------------------------------------------------------- query
    @property
    def seen(self):
        """Total number of items offered so far."""
        return self._seen

    def __len__(self):
        """Current number of items held in the reservoir."""
        return len(self._reservoir)

    @property
    def is_full(self):
        return len(self._reservoir) >= self.k

    @property
    def inclusion_probability(self):
        """Probability that any given seen item is in the sample.

        Exact for unweighted sampling; for weighted sampling this is
        only the unweighted baseline (actual probability depends on
        the item's weight relative to the stream).
        """
        if self._seen == 0:
            return 0.0
        return min(1.0, self.k / self._seen)

    def sample(self):
        """Return the current sample as a new list.

        Weighted samples are ordered by descending A-Res key (most
        strongly selected first); unweighted samples are in reservoir
        slot order.
        """
        if self.weighted:
            ordered = sorted(self._reservoir, key=lambda e: e[0], reverse=True)
            return [item for _, _, item in ordered]
        return list(self._reservoir)

    def reset(self):
        """Empty the reservoir and forget the stream (RNG state kept)."""
        self._seen = 0
        self._reservoir = []
        self._seq = 0
        return self

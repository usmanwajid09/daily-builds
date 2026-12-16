"""Greenwald-Khanna epsilon-approximate quantile sketch.

Maintains a summary of tuples ``(v, g, delta)`` sorted by value ``v``,
where ``g`` is the number of stream elements the tuple accounts for
beyond the previous tuple and ``delta`` bounds the rank uncertainty of
``v``: the true rank of ``v`` lies in
``[sum(g up to v), sum(g up to v) + delta]``.

Periodically (every ``1 / (2*epsilon)`` insertions) tuples are
compressed: a tuple is merged into its successor whenever
``g_i + g_{i+1} + delta_{i+1} <= 2*epsilon*n``, which keeps the summary
at ``O((1/epsilon) log(epsilon*n))`` tuples while guaranteeing that a
phi-quantile query returns a value whose true rank is within
``epsilon*n`` of ``phi*n`` (up to the usual small constant slack).
"""

from __future__ import annotations

import bisect
import math

__all__ = ["QuantileSketchGK"]


def _check_number(x, what="value"):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"{what} must be a real number, got {type(x).__name__}")
    if not math.isfinite(x):
        raise ValueError(f"{what} must be finite, got {x!r}")
    return float(x)


class QuantileSketchGK:
    """Epsilon-approximate quantile summary over a numeric stream."""

    def __init__(self, epsilon=0.01):
        eps = _check_number(epsilon, "epsilon")
        if not 0 < eps < 0.5:
            raise ValueError(f"epsilon must be in (0, 0.5), got {epsilon!r}")
        self.epsilon = eps
        self._tuples = []  # list of [v, g, delta], sorted by v
        self._n = 0
        self._since_compress = 0
        self._compress_every = max(1, int(1.0 / (2 * eps)))

    # -- introspection -------------------------------------------------
    @property
    def count(self) -> int:
        return self._n

    @property
    def summary_size(self) -> int:
        """Number of tuples retained (the memory footprint)."""
        return len(self._tuples)

    def tuples(self):
        """Snapshot of (value, g, delta) tuples, sorted by value."""
        return [(v, g, d) for v, g, d in self._tuples]

    # -- updates -------------------------------------------------------
    def insert(self, value):
        x = _check_number(value)
        self._n += 1
        values = [t[0] for t in self._tuples]
        pos = bisect.bisect_left(values, x)
        if pos == 0 or pos == len(self._tuples):
            delta = 0  # new min/max: rank known exactly
        else:
            delta = max(0, int(2 * self.epsilon * self._n) - 1)
        self._tuples.insert(pos, [x, 1, delta])
        self._since_compress += 1
        if self._since_compress >= self._compress_every:
            self._compress()
            self._since_compress = 0
        return self

    def insert_many(self, values):
        if isinstance(values, (str, bytes)):
            raise ValueError("values must be an iterable of numbers, not a string")
        try:
            iterator = iter(values)
        except TypeError:
            raise ValueError("values must be an iterable of numbers") from None
        for value in iterator:
            self.insert(value)
        return self

    def _compress(self):
        capacity = int(2 * self.epsilon * self._n)
        if capacity < 2 or len(self._tuples) < 3:
            return
        # Merge tuple i into i+1 when their combined rank span is small.
        # Never merge away the first (min) or last (max) tuple.
        i = len(self._tuples) - 2
        while i >= 1:
            _, g, _ = self._tuples[i]
            _, g_next, delta_next = self._tuples[i + 1]
            if g + g_next + delta_next <= capacity:
                self._tuples[i + 1][1] += g
                del self._tuples[i]
            i -= 1

    def compress(self):
        """Force a compression pass (also happens automatically)."""
        self._compress()
        self._since_compress = 0
        return self

    # -- queries -------------------------------------------------------
    def _rank_intervals(self):
        """Yield (value, rank_min, rank_max) per tuple."""
        running = 0
        for v, g, delta in self._tuples:
            running += g
            yield v, running, running + delta

    def quantile(self, phi):
        """Return a value whose true rank is ~phi*n (within epsilon*n)."""
        phi = _check_number(phi, "phi")
        if not 0.0 <= phi <= 1.0:
            raise ValueError(f"phi must be in [0, 1], got {phi!r}")
        if self._n == 0:
            raise ValueError("cannot query quantile of an empty sketch")
        if phi == 0.0:
            return self._tuples[0][0]
        if phi == 1.0:
            return self._tuples[-1][0]
        desired = phi * self._n
        # Pick the tuple whose rank interval comes closest to the target.
        best_value, best_gap = None, None
        for v, rank_min, rank_max in self._rank_intervals():
            if rank_min <= desired <= rank_max:
                gap = 0.0
            else:
                gap = min(abs(desired - rank_min), abs(desired - rank_max))
            if best_gap is None or gap <= best_gap:  # ties: prefer higher value
                best_value, best_gap = v, gap
        return best_value

    def median(self):
        return self.quantile(0.5)

    def min_value(self):
        if self._n == 0:
            raise ValueError("empty sketch has no minimum")
        return self._tuples[0][0]

    def max_value(self):
        if self._n == 0:
            raise ValueError("empty sketch has no maximum")
        return self._tuples[-1][0]

    def estimate_rank(self, value):
        """Approximate rank (count of elements <= value), within epsilon*n."""
        x = _check_number(value)
        if self._n == 0:
            raise ValueError("cannot estimate rank in an empty sketch")
        estimate = 0
        for v, rank_min, rank_max in self._rank_intervals():
            if v <= x:
                estimate = (rank_min + rank_max) // 2
            else:
                break
        return min(estimate, self._n)

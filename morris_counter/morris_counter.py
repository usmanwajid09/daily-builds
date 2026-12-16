"""Morris approximate counters (Morris, Morris+, Morris++).

A Morris counter stores a single small integer ``X``. On each event it
increments ``X`` with probability ``a ** -X`` (base ``a > 1``, classically
2), so ``X`` grows like ``log_a(n)`` and the estimate
``(a**X - 1) / (a - 1)`` is unbiased for the true count ``n`` while
using only O(log log n) bits.

Morris+ averages ``m`` independent Morris counters, cutting the
variance by ``m``. Morris++ takes the median of ``t`` Morris+ groups
(each averaging ``s`` counters), which boosts the success probability
exponentially in ``t`` (median trick). All randomness comes from a
seeded ``random.Random`` so runs are reproducible.
"""

from __future__ import annotations

import math
import random
import statistics

__all__ = ["MorrisCounter", "MorrisPlusCounter", "MorrisPlusPlusCounter"]


def _check_base(base):
    if isinstance(base, bool) or not isinstance(base, (int, float)) \
            or not math.isfinite(base) or base <= 1:
        raise ValueError(f"base must be a finite number > 1, got {base!r}")
    return float(base)


def _check_positive_int(value, what):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive int, got {value!r}")
    return value


class MorrisCounter:
    """Single Morris counter: state X, estimate (a^X - 1)/(a - 1)."""

    def __init__(self, base=2.0, seed=None):
        self.base = _check_base(base)
        self._rng = random.Random(seed)
        self._x = 0

    @property
    def state(self) -> int:
        """The stored exponent X (grows like log_base(n))."""
        return self._x

    def increment(self, count=1):
        _check_positive_int(count, "count")
        for _ in range(count):
            if self._rng.random() < self.base ** (-self._x):
                self._x += 1
        return self

    def estimate(self) -> float:
        return (self.base ** self._x - 1.0) / (self.base - 1.0)

    def reset(self):
        self._x = 0
        return self


class MorrisPlusCounter:
    """Morris+: mean of ``m`` independent Morris counters."""

    def __init__(self, m=50, base=2.0, seed=None):
        self.m = _check_positive_int(m, "m")
        self.base = _check_base(base)
        master = random.Random(seed)
        self._counters = [
            MorrisCounter(base=base, seed=master.randrange(2 ** 63))
            for _ in range(self.m)
        ]

    def increment(self, count=1):
        _check_positive_int(count, "count")
        for counter in self._counters:
            counter.increment(count)
        return self

    def estimate(self) -> float:
        return statistics.fmean(c.estimate() for c in self._counters)

    def states(self):
        return [c.state for c in self._counters]

    def reset(self):
        for counter in self._counters:
            counter.reset()
        return self


class MorrisPlusPlusCounter:
    """Morris++: median of ``t`` Morris+ groups of ``s`` counters each."""

    def __init__(self, s=20, t=15, base=2.0, seed=None):
        self.s = _check_positive_int(s, "s")
        self.t = _check_positive_int(t, "t")
        self.base = _check_base(base)
        master = random.Random(seed)
        self._groups = [
            MorrisPlusCounter(m=s, base=base, seed=master.randrange(2 ** 63))
            for _ in range(t)
        ]

    @property
    def num_counters(self) -> int:
        return self.s * self.t

    def increment(self, count=1):
        _check_positive_int(count, "count")
        for group in self._groups:
            group.increment(count)
        return self

    def group_estimates(self):
        return [g.estimate() for g in self._groups]

    def estimate(self) -> float:
        return statistics.median(self.group_estimates())

    def reset(self):
        for group in self._groups:
            group.reset()
        return self

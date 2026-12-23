"""Per-key rate limiters: token bucket and sliding window.

Both limiters track state independently per key (e.g. per user or
per IP address) and accept an injectable ``clock`` callable returning
seconds as a float, so tests can drive time deterministically instead
of sleeping.  The default clock is ``time.monotonic``.

- :class:`TokenBucket` allows bursts up to ``capacity`` and refills
  continuously at ``refill_rate`` tokens per second.
- :class:`SlidingWindowLimiter` allows at most ``limit`` events in
  any trailing ``window_seconds`` interval (exact sliding window,
  not fixed buckets, so there is no boundary double-burst).
"""

from __future__ import annotations

import time
from collections import deque

__all__ = ["TokenBucket", "SlidingWindowLimiter"]


def _validate_positive_number(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return float(value)


def _validate_clock(clock):
    if not callable(clock):
        raise ValueError(f"clock must be callable, got {clock!r}")
    return clock


def _validate_key(key):
    try:
        hash(key)
    except TypeError:
        raise ValueError(f"key must be hashable, got {key!r}") from None
    return key


class TokenBucket:
    """Token-bucket limiter with independent buckets per key.

    ``capacity`` is the burst size (max tokens), ``refill_rate`` is
    tokens added per second.  Buckets start full unless
    ``initial_tokens`` is given.  ``allow(key, cost=1)`` consumes
    ``cost`` tokens if available and returns whether it succeeded;
    a rejected request consumes nothing.
    """

    def __init__(self, capacity, refill_rate, clock=time.monotonic,
                 initial_tokens=None):
        self.capacity = _validate_positive_number("capacity", capacity)
        self.refill_rate = _validate_positive_number(
            "refill_rate", refill_rate)
        self._clock = _validate_clock(clock)
        if initial_tokens is None:
            initial_tokens = self.capacity
        if (isinstance(initial_tokens, bool)
                or not isinstance(initial_tokens, (int, float))):
            raise ValueError(
                f"initial_tokens must be a number, got {initial_tokens!r}")
        if not 0 <= initial_tokens <= self.capacity:
            raise ValueError(
                f"initial_tokens must be between 0 and capacity "
                f"({self.capacity}), got {initial_tokens!r}")
        self._initial_tokens = float(initial_tokens)
        self._buckets = {}  # key -> [tokens, last_refill_time]

    def _bucket(self, key):
        now = self._clock()
        state = self._buckets.get(key)
        if state is None:
            state = [self._initial_tokens, now]
            self._buckets[key] = state
            return state
        elapsed = now - state[1]
        if elapsed > 0:
            state[0] = min(self.capacity,
                           state[0] + elapsed * self.refill_rate)
            state[1] = now
        return state

    def _validate_cost(self, cost):
        cost = _validate_positive_number("cost", cost)
        if cost > self.capacity:
            raise ValueError(
                f"cost {cost} can never fit in capacity {self.capacity}")
        return cost

    def allow(self, key="default", cost=1):
        """Consume ``cost`` tokens for ``key``; True if allowed."""
        _validate_key(key)
        cost = self._validate_cost(cost)
        state = self._bucket(key)
        if state[0] >= cost:
            state[0] -= cost
            return True
        return False

    def available(self, key="default"):
        """Return tokens currently available for ``key``."""
        _validate_key(key)
        return self._bucket(key)[0]

    def retry_after(self, key="default", cost=1):
        """Seconds until ``cost`` tokens will be available (0 if now)."""
        _validate_key(key)
        cost = self._validate_cost(cost)
        tokens = self._bucket(key)[0]
        if tokens >= cost:
            return 0.0
        return (cost - tokens) / self.refill_rate

    def reset(self, key=None):
        """Reset one key's bucket, or all buckets when ``key`` is None."""
        if key is None:
            self._buckets.clear()
        else:
            _validate_key(key)
            self._buckets.pop(key, None)


class SlidingWindowLimiter:
    """Allow at most ``limit`` events per key per trailing window.

    ``allow(key)`` records the event and returns True, or returns
    False (recording nothing) when ``limit`` events already fall
    inside the last ``window_seconds``.  An event exactly
    ``window_seconds`` old no longer counts.
    """

    def __init__(self, limit, window_seconds, clock=time.monotonic):
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")
        self.limit = limit
        self.window_seconds = _validate_positive_number(
            "window_seconds", window_seconds)
        self._clock = _validate_clock(clock)
        self._events = {}  # key -> deque of timestamps

    def _pruned(self, key):
        now = self._clock()
        events = self._events.setdefault(key, deque())
        cutoff = now - self.window_seconds
        while events and events[0] <= cutoff:
            events.popleft()
        return events, now

    def allow(self, key="default"):
        """Record an event for ``key`` if under the limit."""
        _validate_key(key)
        events, now = self._pruned(key)
        if len(events) >= self.limit:
            return False
        events.append(now)
        return True

    def count(self, key="default"):
        """Return events for ``key`` inside the current window."""
        _validate_key(key)
        events, _ = self._pruned(key)
        return len(events)

    def remaining(self, key="default"):
        """Return how many more events ``key`` may make right now."""
        return self.limit - self.count(key)

    def retry_after(self, key="default"):
        """Seconds until the next event is allowed (0 if now)."""
        _validate_key(key)
        events, now = self._pruned(key)
        if len(events) < self.limit:
            return 0.0
        return events[0] + self.window_seconds - now

    def reset(self, key=None):
        """Forget one key's events, or all keys when ``key`` is None."""
        if key is None:
            self._events.clear()
        else:
            _validate_key(key)
            self._events.pop(key, None)

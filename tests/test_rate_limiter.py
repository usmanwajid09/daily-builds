"""Tests for rate_limiter (deterministic fake clock, per-key state)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from rate_limiter.rate_limiter import SlidingWindowLimiter, TokenBucket


class FakeClock:
    def __init__(self, start=0.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_token_bucket_burst_then_reject():
    bucket = TokenBucket(capacity=3, refill_rate=1.0, clock=FakeClock())
    assert [bucket.allow("a") for _ in range(5)] == \
        [True, True, True, False, False]


def test_token_bucket_refills_over_time():
    clock = FakeClock()
    bucket = TokenBucket(capacity=2, refill_rate=1.0, clock=clock)
    assert bucket.allow("a") and bucket.allow("a")
    assert not bucket.allow("a")
    clock.advance(1.0)
    assert bucket.allow("a")
    assert not bucket.allow("a")


def test_token_bucket_refill_caps_at_capacity():
    clock = FakeClock()
    bucket = TokenBucket(capacity=2, refill_rate=10.0, clock=clock)
    bucket.allow("a")
    clock.advance(100.0)
    assert bucket.available("a") == 2.0


def test_token_bucket_per_key_isolation():
    bucket = TokenBucket(capacity=1, refill_rate=1.0, clock=FakeClock())
    assert bucket.allow("a")
    assert not bucket.allow("a")
    assert bucket.allow("b")  # other key unaffected


def test_token_bucket_cost():
    bucket = TokenBucket(capacity=5, refill_rate=1.0, clock=FakeClock())
    assert bucket.allow("a", cost=3)
    assert bucket.available("a") == 2.0
    assert not bucket.allow("a", cost=3)
    assert bucket.available("a") == 2.0  # rejection consumed nothing
    assert bucket.allow("a", cost=2)


def test_token_bucket_retry_after():
    clock = FakeClock()
    bucket = TokenBucket(capacity=1, refill_rate=2.0, clock=clock)
    assert bucket.retry_after("a") == 0.0
    bucket.allow("a")
    assert bucket.retry_after("a") == pytest.approx(0.5)
    clock.advance(0.25)
    assert bucket.retry_after("a") == pytest.approx(0.25)


def test_token_bucket_initial_tokens_and_reset():
    clock = FakeClock()
    bucket = TokenBucket(capacity=4, refill_rate=1.0, clock=clock,
                         initial_tokens=0)
    assert not bucket.allow("a")
    clock.advance(2.0)
    assert bucket.available("a") == 2.0
    bucket.reset("a")
    assert bucket.available("a") == 0.0  # back to initial state
    bucket.reset()
    assert bucket.available("b") == 0.0


def test_token_bucket_validation():
    for kwargs in ({"capacity": 0, "refill_rate": 1},
                   {"capacity": -1, "refill_rate": 1},
                   {"capacity": 1, "refill_rate": 0},
                   {"capacity": "x", "refill_rate": 1},
                   {"capacity": True, "refill_rate": 1},
                   {"capacity": 1, "refill_rate": float("inf")},
                   {"capacity": 2, "refill_rate": 1, "initial_tokens": 3},
                   {"capacity": 2, "refill_rate": 1, "initial_tokens": -1}):
        with pytest.raises(ValueError):
            TokenBucket(**kwargs)
    with pytest.raises(ValueError):
        TokenBucket(1, 1, clock="not callable")
    bucket = TokenBucket(capacity=2, refill_rate=1.0, clock=FakeClock())
    for bad_cost in (0, -1, 3, "x"):
        with pytest.raises(ValueError):
            bucket.allow("a", cost=bad_cost)
    with pytest.raises(ValueError):
        bucket.allow(["unhashable"])


def test_sliding_window_limit_and_expiry():
    clock = FakeClock()
    window = SlidingWindowLimiter(limit=2, window_seconds=10, clock=clock)
    assert window.allow("a")
    clock.advance(5)
    assert window.allow("a")
    assert not window.allow("a")
    clock.advance(5)  # t=10: first event exactly 10s old, expired
    assert window.allow("a")
    assert window.count("a") == 2


def test_sliding_window_no_boundary_double_burst():
    clock = FakeClock()
    window = SlidingWindowLimiter(limit=2, window_seconds=10, clock=clock)
    clock.advance(9)
    assert window.allow("a") and window.allow("a")
    clock.advance(2)  # t=11: fixed window would reset; sliding must not
    assert not window.allow("a")
    clock.advance(8)  # t=19: t=9 events expire
    assert window.allow("a")


def test_sliding_window_per_key_and_remaining():
    window = SlidingWindowLimiter(limit=3, window_seconds=60,
                                  clock=FakeClock())
    window.allow("a")
    window.allow("a")
    assert window.count("a") == 2
    assert window.remaining("a") == 1
    assert window.count("b") == 0
    assert window.remaining("b") == 3


def test_sliding_window_retry_after_and_rejection_not_recorded():
    clock = FakeClock()
    window = SlidingWindowLimiter(limit=1, window_seconds=10, clock=clock)
    assert window.retry_after("a") == 0.0
    assert window.allow("a")
    clock.advance(4)
    assert not window.allow("a")
    assert window.count("a") == 1  # rejection recorded nothing
    assert window.retry_after("a") == pytest.approx(6.0)


def test_sliding_window_reset():
    window = SlidingWindowLimiter(limit=1, window_seconds=60,
                                  clock=FakeClock())
    assert window.allow("a")
    assert not window.allow("a")
    window.reset("a")
    assert window.allow("a")
    window.reset()
    assert window.count("a") == 0


def test_sliding_window_validation():
    for kwargs in ({"limit": 0, "window_seconds": 10},
                   {"limit": -1, "window_seconds": 10},
                   {"limit": 2.5, "window_seconds": 10},
                   {"limit": True, "window_seconds": 10},
                   {"limit": 2, "window_seconds": 0},
                   {"limit": 2, "window_seconds": -5},
                   {"limit": 2, "window_seconds": "x"}):
        with pytest.raises(ValueError):
            SlidingWindowLimiter(**kwargs)
    with pytest.raises(ValueError):
        SlidingWindowLimiter(1, 10, clock=42)
    window = SlidingWindowLimiter(1, 10, clock=FakeClock())
    with pytest.raises(ValueError):
        window.allow({"unhashable": 1})


def test_default_clock_works():
    bucket = TokenBucket(capacity=1, refill_rate=1000.0)
    assert bucket.allow()
    window = SlidingWindowLimiter(limit=1, window_seconds=60)
    assert window.allow()
    assert not window.allow()

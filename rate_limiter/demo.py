"""Demo: burst + refill and sliding window, driven by a fake clock."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rate_limiter.rate_limiter import SlidingWindowLimiter, TokenBucket


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def main():
    clock = FakeClock()
    bucket = TokenBucket(capacity=3, refill_rate=1.0, clock=clock)
    results = [bucket.allow("user-a") for _ in range(5)]
    print(f"token bucket burst of 5 (capacity 3): {results}")
    print(f"retry after: {bucket.retry_after('user-a'):.1f}s, "
          f"user-b unaffected: {bucket.allow('user-b')}")
    clock.now += 2.0
    print(f"after 2s refill, available: {bucket.available('user-a'):.1f}, "
          f"allow: {bucket.allow('user-a')}")

    clock.now = 0.0
    window = SlidingWindowLimiter(limit=2, window_seconds=10, clock=clock)
    print(f"\nsliding window (2 per 10s) at t=0: "
          f"{[window.allow('ip-1') for _ in range(3)]}")
    clock.now = 10.0
    print(f"at t=10 (oldest expired): allow={window.allow('ip-1')}, "
          f"count={window.count('ip-1')}, remaining={window.remaining('ip-1')}")


if __name__ == "__main__":
    main()

# rate_limiter

Per-key rate limiters with an injectable clock (deterministic tests,
no sleeping): a token bucket (burst up to `capacity`, continuous
refill) and an exact sliding-window limiter (at most `limit` events
in any trailing `window_seconds`). Standard library only.

## Usage

```python
from rate_limiter.rate_limiter import TokenBucket, SlidingWindowLimiter

bucket = TokenBucket(capacity=10, refill_rate=2.0)  # 2 tokens/sec
bucket.allow("user-42")          # True, consumes 1 token
bucket.allow("user-42", cost=5)  # heavier requests cost more
bucket.retry_after("user-42")    # seconds until next token

window = SlidingWindowLimiter(limit=100, window_seconds=60)
window.allow("203.0.113.7")      # True until 100 events in last 60s
window.remaining("203.0.113.7")
```

Keys are independent (one user's burst never blocks another), a
rejected request consumes/records nothing, and invalid parameters
(non-positive capacity/rate/window, non-integer limit, cost above
capacity, unhashable key) raise `ValueError`. Pass `clock=` a
callable returning seconds to control time in tests.

## Demo

```bash
python rate_limiter/demo.py
```

## Tests

```bash
python -m pytest tests/test_rate_limiter.py -q
```

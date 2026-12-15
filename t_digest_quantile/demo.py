import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random

from t_digest_quantile.t_digest_quantile import TDigest


def main():
    rng = random.Random(42)
    # Simulated API latencies (ms): mostly fast, a slow tail.
    digest = TDigest(compression=100)
    exact = []
    for _ in range(50_000):
        latency = rng.lognormvariate(4.0, 0.6)
        digest.add(latency)
        exact.append(latency)
    exact.sort()

    print(f"observations : {int(digest.count)}")
    print(f"centroids    : {len(digest)} (vs {len(exact)} stored values)")
    print(f"min / max    : {digest.min:.1f} / {digest.max:.1f} ms")
    for q in (0.5, 0.9, 0.95, 0.99, 0.999):
        estimate = digest.quantile(q)
        truth = exact[min(len(exact) - 1, int(q * len(exact)))]
        print(f"p{q * 100:<6g} estimate {estimate:8.1f} ms   exact {truth:8.1f} ms")
    print(f"cdf(100 ms)  : {digest.cdf(100.0):.3f} of requests under 100 ms")

    # Merge two shard digests and check the combined median.
    left, right = TDigest(), TDigest()
    left.add_many(range(0, 5000))
    right.add_many(range(5000, 10000))
    left.merge(right)
    print(f"merged median of 0..9999: {left.median():.1f} (exact 4999.5)")


if __name__ == "__main__":
    main()

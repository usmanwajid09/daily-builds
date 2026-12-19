"""Demo: t-Digest latency percentiles vs exact percentiles."""

import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from t_digest.t_digest import TDigest


def exact_quantile(sorted_values, q):
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def main():
    rng = random.Random(42)
    # Log-normal-ish latencies in ms with a long tail.
    latencies = [rng.lognormvariate(3.5, 0.9) for _ in range(100_000)]
    digest = TDigest(compression=100)
    digest.add_many(latencies)
    ordered = sorted(latencies)

    print(f"n={len(latencies)} mean={digest.mean:.2f}ms "
          f"(exact {statistics.fmean(latencies):.2f}) "
          f"centroids={len(digest.centroids)}")
    for q in (0.5, 0.9, 0.95, 0.99, 0.999):
        est, exact = digest.quantile(q), exact_quantile(ordered, q)
        print(f"p{q * 100:<5g} estimate={est:>8.2f}ms exact={exact:>8.2f}ms "
              f"error={100.0 * (est - exact) / exact:+.2f}%")
    print(f"cdf(50ms)={digest.cdf(50.0):.4f} "
          f"(exact {sum(v <= 50.0 for v in latencies) / len(latencies):.4f})")

    # Merging per-host digests gives the fleet-wide picture.
    hosts = [TDigest(compression=100) for _ in range(4)]
    for i, value in enumerate(latencies):
        hosts[i % 4].add(value)
    merged = TDigest(compression=100)
    for host in hosts:
        merged.merge(host)
    print(f"merged 4 hosts: p99={merged.quantile(0.99):.2f}ms "
          f"vs single digest p99={digest.quantile(0.99):.2f}ms")


if __name__ == "__main__":
    main()

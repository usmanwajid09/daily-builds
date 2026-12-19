"""Demo: HyperLogLog distinct counting vs the exact count."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hyperloglog.hyperloglog import HyperLogLog


def main():
    rng = random.Random(42)
    for distinct in (100, 10_000, 200_000):
        # Each distinct id appears 1-3 times, shuffled: duplicates included.
        stream = [f"user_{i}" for i in range(distinct)
                  for _ in range(rng.randint(1, 3))]
        rng.shuffle(stream)
        hll = HyperLogLog(precision=14, seed=7)
        hll.add_many(stream)
        est = hll.estimate()
        err = 100.0 * (est - distinct) / distinct
        print(f"true distinct={distinct:<7} stream={len(stream):<7} "
              f"estimate={est:>10.1f} error={err:+.2f}% "
              f"(registers={hll.m}, expected rel. error "
              f"~{100 * hll.relative_error:.2f}%)")

    left, right = HyperLogLog(precision=12), HyperLogLog(precision=12)
    left.add_many(f"a_{i}" for i in range(5_000))
    right.add_many(f"a_{i}" for i in range(2_500, 7_500))
    left.merge(right)
    print(f"merged union of [0,5000) and [2500,7500): "
          f"estimate={left.estimate():.1f} (true 7500)")


if __name__ == "__main__":
    main()

"""Demo: uniform and weighted reservoir sampling over a stream."""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reservoir_sampling.reservoir_sampling import (
    ReservoirSampler,
    WeightedReservoirSampler,
)


def main():
    sampler = ReservoirSampler(k=10, seed=42)
    sampler.add_many(range(100_000))  # stream; never stored
    print(f"uniform k=10 from 0..99999 (seen={sampler.seen}): "
          f"{sorted(sampler.sample)}")

    # Uniformity check: k=1 over 4 items, many seeded trials.
    counts = Counter()
    for seed in range(4_000):
        s = ReservoirSampler(k=1, seed=seed)
        s.add_many(list("abcd"))
        counts[s.sample[0]] += 1
    print("k=1 pick frequencies over 4000 trials (expect ~1000 each): "
          f"{dict(sorted(counts.items()))}")

    # Weighted: 'heavy' has 100x the weight of each light item.
    weighted = WeightedReservoirSampler(k=3, seed=42)
    weighted.add("heavy", weight=100.0)
    for i in range(100):
        weighted.add(f"light_{i}", weight=1.0)
    print(f"weighted k=3, one item at weight 100 vs 100 at weight 1: "
          f"{weighted.sample}")

    wins = 0
    for seed in range(500):
        w = WeightedReservoirSampler(k=1, seed=seed)
        w.add("heavy", weight=9.0)
        w.add("light", weight=1.0)
        wins += w.sample == ["heavy"]
    print(f"weight 9 vs 1, k=1: heavy picked {wins}/500 times "
          f"(expect ~450 = 90%)")


if __name__ == "__main__":
    main()

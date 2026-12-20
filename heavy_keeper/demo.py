"""Demo: HeavyKeeper top-10 on a Zipf-skewed stream."""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from heavy_keeper.heavy_keeper import HeavyKeeper


def main():
    rng = random.Random(42)
    items = [f"item_{i}" for i in range(20_000)]
    weights = [1.0 / (i + 1) for i in range(20_000)]  # Zipf-like skew
    stream = rng.choices(items, weights=weights, k=200_000)
    truth = Counter(stream)

    keeper = HeavyKeeper(k=10, width=1024, depth=4, seed=7)
    keeper.add_many(stream)

    print(f"stream={len(stream)} distinct={len(truth)} "
          f"buckets={keeper.width * keeper.depth}")
    print(f"{'item':<12} {'true':>7} {'estimate':>9}")
    for item, est in keeper.top():
        print(f"{item:<12} {truth[item]:>7} {est:>9}")
    true_top = {item for item, _ in truth.most_common(10)}
    found = {item for item, _ in keeper.top()}
    print(f"true top-10 recovered: {len(true_top & found)}/10")
    print(f"cold item_19999 (true {truth['item_19999']}) "
          f"estimate: {keeper.estimate('item_19999')}")


if __name__ == "__main__":
    main()

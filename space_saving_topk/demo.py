import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from collections import Counter

from space_saving_topk.space_saving_topk import SpaceSaving


def main():
    # Zipf-like stream: a few hot keys, a long tail of rare ones.
    rng = random.Random(42)
    keys = [f"key-{i}" for i in range(5000)]
    weights = [1.0 / (i + 1) for i in range(len(keys))]
    stream = rng.choices(keys, weights=weights, k=100_000)
    truth = Counter(stream)

    summary = SpaceSaving(capacity=100)
    summary.add_many(stream)
    print(f"stream: {summary.total} events, {len(truth)} distinct keys, "
          f"tracking only {len(summary)} counters")
    print(f"{'item':<10} {'estimate':>9} {'error<=':>8} {'true':>8}")
    for item, estimate, error in summary.top_k(10):
        print(f"{item:<10} {estimate:>9} {error:>8} {truth[item]:>8}")

    true_top10 = {item for item, _ in truth.most_common(10)}
    found_top10 = {item for item, _, _ in summary.top_k(10)}
    print(f"true top-10 all found: {true_top10 == found_top10}")
    print(f"max error bound (total/capacity): {summary.max_error:.0f}")


if __name__ == "__main__":
    main()

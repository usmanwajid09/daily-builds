"""Demo: Misra-Gries finds heavy hitters in a skewed stream."""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from misra_gries_topk.misra_gries_topk import MisraGries


def main():
    rng = random.Random(11)
    stream = (["/home"] * 8000 + ["/search"] * 6000 + ["/login"] * 4000
              + [f"/page-{rng.randrange(5000)}" for _ in range(12000)])
    rng.shuffle(stream)
    truth = Counter(stream)
    summary = MisraGries(k=10).update_many(stream)
    print(f"n={summary.total} counters kept={summary.num_counters}/10 "
          f"error bound=+/-{summary.error_bound():.0f}")
    for item, estimate in summary.top(3):
        print(f"{item}: true={truth[item]} estimate={estimate}")
    print(f"heavy hitters (phi=0.10): {[i for i, _ in summary.heavy_hitters(0.10)]}")


if __name__ == "__main__":
    main()

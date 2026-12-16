"""Demo: GK sketch quantiles vs exact quantiles on a shuffled stream."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantile_sketch_gk.quantile_sketch_gk import QuantileSketchGK


def main():
    rng = random.Random(42)
    data = list(range(10_000))
    rng.shuffle(data)
    sketch = QuantileSketchGK(epsilon=0.01).insert_many(data)
    print(f"n={sketch.count} epsilon=0.01 tuples kept={sketch.summary_size} "
          f"(vs {len(data)} raw values)")
    exact = sorted(data)
    for phi in (0.25, 0.5, 0.9, 0.99):
        approx = sketch.quantile(phi)
        true_rank = exact.index(int(approx)) + 1
        print(f"phi={phi:.2f} approx={approx:.0f} true_rank={true_rank} "
              f"target={phi * len(data):.0f} rank_error={abs(true_rank - phi * len(data)):.0f} "
              f"(bound {0.01 * len(data):.0f})")


if __name__ == "__main__":
    main()

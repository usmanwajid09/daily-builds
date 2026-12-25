"""Demo: packing a trekking bag three ways."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knapsack_dp.knapsack_dp import (fractional_knapsack, knapsack_01,
                                       unbounded_knapsack)


def main():
    items = ["tent", "stove", "food pack", "camera", "book", "jacket"]
    weights = [4, 2, 3, 2, 1, 2]
    values = [9, 6, 7, 8, 3, 5]
    capacity = 8
    best, chosen = knapsack_01(weights, values, capacity)
    print(f"0/1: value={best} items={[items[i] for i in chosen]} "
          f"weight={sum(weights[i] for i in chosen)}/{capacity}")
    best_u, counts = unbounded_knapsack(weights, values, capacity)
    print(f"unbounded: value={best_u} counts={dict(zip(items, counts))}")
    best_f, frac = fractional_knapsack(weights, values, capacity)
    print(f"fractional bound: value={best_f:.2f} fractions={[round(f, 2) for f in frac]}")


if __name__ == "__main__":
    main()

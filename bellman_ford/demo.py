"""Demo: shortest paths through negative edges, plus a negative cycle."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bellman_ford.bellman_ford import (
    NegativeCycleError,
    bellman_ford,
    reconstruct_path,
)

# Classic CLRS example graph (s, t, x, y, z) with negative edges.
EDGES = [
    ("s", "t", 6), ("s", "y", 7),
    ("t", "x", 5), ("t", "y", 8), ("t", "z", -4),
    ("x", "t", -2),
    ("y", "x", -3), ("y", "z", 9),
    ("z", "x", 7), ("z", "s", 2),
]


def main():
    distances, predecessors = bellman_ford(EDGES, "s")
    for node in ("s", "t", "x", "y", "z"):
        path = reconstruct_path(predecessors, "s", node)
        print(f"s -> {node}: distance {distances[node]:g} "
              f"via {' -> '.join(path)}")

    # A rebate loop that pays you to go around it: no shortest path.
    arbitrage = [("USD", "EUR", -1), ("EUR", "GBP", -1),
                 ("GBP", "USD", -1)]
    try:
        bellman_ford(arbitrage, "USD")
    except NegativeCycleError as exc:
        print(f"\nnegative cycle detected: {exc}")


if __name__ == "__main__":
    main()

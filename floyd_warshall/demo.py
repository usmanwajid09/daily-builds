"""Demo: all-pairs shortest paths on a small road network."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from floyd_warshall.floyd_warshall import (
    NegativeCycleError,
    floyd_warshall,
    from_edges,
    reconstruct_path,
)

CITIES = ["Lahore", "Gujranwala", "Sialkot", "Faisalabad", "Multan"]
# (from, to, km) -- note the cheap indirect routes via Gujranwala.
ROADS = [
    (0, 1, 80), (1, 0, 80),
    (1, 2, 50), (2, 1, 50),
    (0, 2, 160), (2, 0, 160),
    (0, 3, 130), (3, 0, 130),
    (3, 4, 240), (4, 3, 240),
    (0, 4, 340), (4, 0, 340),
]


def main():
    dist, next_hop = floyd_warshall(from_edges(len(CITIES), ROADS))
    print("shortest distances (km):")
    print("            " + "".join(f"{c:>12}" for c in CITIES))
    for i, city in enumerate(CITIES):
        row = "".join(
            f"{'inf':>12}" if math.isinf(dist[i, j]) else f"{dist[i, j]:>12g}"
            for j in range(len(CITIES)))
        print(f"{city:>12}{row}")
    path = reconstruct_path(next_hop, 2, 4)
    print(f"\nSialkot -> Multan: {dist[2, 4]:g} km via "
          f"{' -> '.join(CITIES[i] for i in path)}")

    try:
        floyd_warshall([[0, 1, math.inf], [math.inf, 0, -3],
                        [-1, math.inf, 0]])
    except NegativeCycleError as exc:
        print(f"negative cycle detected: {exc}")


if __name__ == "__main__":
    main()

"""Demo: cheapest cable network connecting six sites (Prim's MST)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prim_mst.prim_mst import minimum_spanning_forest, prim_mst

# Undirected links between sites, weight = cable cost.
EDGES = [
    ("A", "B", 4), ("A", "C", 2),
    ("B", "C", 1), ("B", "D", 5),
    ("C", "D", 8), ("C", "E", 10),
    ("D", "E", 2), ("D", "F", 6),
    ("E", "F", 3),
]


def main():
    total, chosen = prim_mst(EDGES, start="A")
    print("minimum spanning tree (cheapest cable network):")
    for u, v, w in chosen:
        print(f"  {u} -- {v}: {w:g}")
    print(f"total cost: {total:g} for {len(chosen)} links, 6 sites")

    # A seventh isolated site: prim_mst would refuse, forest copes.
    total, chosen, components = minimum_spanning_forest(EDGES, num_nodes=None)
    print(f"\nforest check on same graph: {components} component(s), "
          f"total {total:g}")


if __name__ == "__main__":
    main()

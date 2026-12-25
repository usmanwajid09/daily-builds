"""Demo: cheapest network connecting six towns (Kruskal MST)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kruskal_mst.kruskal_mst import kruskal_mst


def main():
    towns = ["Lahore", "Kasur", "Okara", "Sahiwal", "Pakpattan", "Vehari"]
    roads = [(0, 1, 55), (0, 2, 110), (1, 2, 70), (2, 3, 45), (2, 4, 60),
             (3, 4, 40), (3, 5, 95), (4, 5, 65), (1, 4, 120), (0, 3, 180)]
    mst, total, components = kruskal_mst(len(towns), roads)
    for u, v, w in mst:
        print(f"{towns[u]:9s} - {towns[v]:9s} {w} km")
    print(f"total {total} km, components {components}, edges {len(mst)}")


if __name__ == "__main__":
    main()

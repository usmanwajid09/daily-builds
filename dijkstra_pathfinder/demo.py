"""Demo: cheapest route across a small city road network."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dijkstra_pathfinder.dijkstra_pathfinder import (build_graph, dijkstra,
                                                     shortest_path)


def main():
    roads = build_graph([
        ("Lahore", "Gujranwala", 70), ("Lahore", "Sheikhupura", 40),
        ("Sheikhupura", "Gujranwala", 45), ("Gujranwala", "Sialkot", 55),
        ("Sheikhupura", "Faisalabad", 90), ("Lahore", "Faisalabad", 130),
        ("Faisalabad", "Sargodha", 85), ("Gujranwala", "Sargodha", 150),
    ], undirected=True)
    roads["Gilgit"] = {}  # isolated node: no roads in this toy network

    print("distances from Lahore (km):")
    for city, dist in sorted(dijkstra(roads, "Lahore").items(),
                             key=lambda kv: kv[1]):
        label = "unreachable" if dist == float("inf") else f"{dist:.0f}"
        print(f"  {city:12} {label}")
    dist, path = shortest_path(roads, "Lahore", "Sargodha")
    print(f"Lahore -> Sargodha: {dist:.0f} km via {' -> '.join(path)}")
    dist, path = shortest_path(roads, "Lahore", "Gilgit")
    print(f"Lahore -> Gilgit: distance={dist}, path={path} (unreachable)")


if __name__ == "__main__":
    main()

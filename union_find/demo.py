"""Demo: connected components of a small friendship / road network."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from union_find.union_find import UnionFind


def main():
    roads = [("Lahore", "Kasur"), ("Kasur", "Okara"), ("Lahore", "Sheikhupura"),
             ("Karachi", "Hyderabad"), ("Hyderabad", "Sukkur"),
             ("Quetta", "Sibi")]
    uf = UnionFind.from_pairs(roads)
    uf.add("Gilgit")  # isolated town, no roads in the list

    print(f"{len(uf)} towns in {uf.component_count()} connected regions:")
    for group in sorted(uf.components(), key=len, reverse=True):
        print(f"  {len(group)} town(s): {', '.join(sorted(group))}")
    print(f"Lahore <-> Okara connected: {uf.connected('Lahore', 'Okara')}")
    print(f"Lahore <-> Karachi connected: {uf.connected('Lahore', 'Karachi')}")
    print(f"adding Lahore-Karachi motorway merges regions: "
          f"{uf.union('Lahore', 'Karachi')}, now {uf.component_count()} regions, "
          f"Lahore's region has {uf.size('Lahore')} towns")
    print(f"re-adding the same road merges nothing: "
          f"{uf.union('Lahore', 'Karachi')}")


if __name__ == "__main__":
    main()

"""Demo: frequency table queries and find-by-order with a Fenwick tree."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fenwick_tree.fenwick_tree import FenwickTree


def main():
    # Copies sold per issue #1..#8 of a comic run.
    tree = FenwickTree([3, 0, 5, 2, 7, 1, 0, 4])
    print(f"values        {tree.to_list()}")
    print(f"total sold    {tree.total()}")
    print(f"prefix to #4  {tree.prefix_sum(3)}  (issues 1-4)")
    print(f"range #3-#6   {tree.range_sum(2, 5)}")
    print(f"10th copy was issue #{tree.find_kth(10) + 1}, "
          f"1st copy issue #{tree.find_kth(1) + 1}, "
          f"last copy issue #{tree.find_kth(tree.total()) + 1}")
    tree.add(1, 6)  # issue #2 restocked and selling
    print(f"\nafter add(issue #2, +6): {tree.to_list()}")
    print(f"total {tree.total()}, 10th copy now issue "
          f"#{tree.find_kth(10) + 1}")
    tree.set(4, 0)
    print(f"after set(issue #5, 0):  {tree.to_list()}, total {tree.total()}")


if __name__ == "__main__":
    main()

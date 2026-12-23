"""Demo: range queries, a point update and a lazy range add."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segment_tree.segment_tree import SegmentTree


def main():
    tree = SegmentTree([5, 2, 8, 1, 9, 3, 7, 4])
    print(f"values: {tree.to_list()}")
    print(f"sum[0..7]={tree.range_sum(0, 7)}  min={tree.range_min(0, 7)}  "
          f"max={tree.range_max(0, 7)}")
    print(f"sum[2..5]={tree.range_sum(2, 5)}  min[2..5]={tree.range_min(2, 5)}")
    tree.point_update(3, 10)
    print(f"after point_update(3, 10): {tree.to_list()}  "
          f"sum={tree.range_sum(0, 7)}")
    tree.range_add(1, 4, 100)
    print(f"after range_add(1, 4, +100): {tree.to_list()}")
    print(f"sum[0..7]={tree.range_sum(0, 7)}  min={tree.range_min(0, 7)}  "
          f"max={tree.range_max(0, 7)}")


if __name__ == "__main__":
    main()

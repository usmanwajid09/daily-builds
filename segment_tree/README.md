# segment_tree

A segment tree over a numeric array supporting range sum/min/max queries,
point updates and lazy range adds, all in O(log n). Ranges are inclusive
on both ends.

## Usage

```python
from segment_tree.segment_tree import SegmentTree

tree = SegmentTree([5, 2, 8, 1, 9])
tree.range_sum(0, 4)    # 25
tree.range_min(1, 3)    # 1
tree.point_update(3, 10)
tree.range_add(0, 2, 100)   # lazy
tree.to_list()          # [105, 102, 108, 10, 9]
```

## API

- `range_sum(left, right)`, `range_min(left, right)`, `range_max(left, right)`
- `point_update(index, value)`, `range_add(left, right, delta)`
- `to_list()`, `len(tree)`

Empty input raises `ValueError`; non-numeric values `TypeError`;
out-of-range indices `IndexError`; `left > right` `ValueError`.

Run the demo: `python segment_tree/demo.py`

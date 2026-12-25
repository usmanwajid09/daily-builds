# fenwick_tree

Fenwick tree (binary indexed tree): point updates and prefix sums in
O(log n), O(n) build from initial values, 0-based indices with
inclusive ranges. `find_kth(k)` finds by order (smallest index whose
prefix sum reaches `k`, 1-based) for non-negative frequency tables —
the classic order-statistics / inversion-counting structure.

## Usage

```python
from fenwick_tree.fenwick_tree import FenwickTree

tree = FenwickTree([3, 0, 5, 2, 7])   # or FenwickTree(100) for zeros
tree.prefix_sum(2)     # 8   (indices 0..2)
tree.range_sum(1, 3)   # 7   (inclusive)
tree.total()           # 17
tree.add(1, 4)         # point update; tree.set(i, v) also available
tree.find_kth(10)      # first index with prefix sum >= 10
tree[1], len(tree), tree.to_list()
```

Out-of-range indices, empty/non-finite values, `left > right`, and
`find_kth` with `k` outside `1..total` or negative values present
raise `ValueError`.

## Demo

```bash
python fenwick_tree/demo.py
```

## Tests

```bash
python -m pytest tests/test_fenwick_tree.py -q
```

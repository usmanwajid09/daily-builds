# kruskal_mst

Kruskal's minimum spanning tree from scratch with union-find (path
compression + union by size). Handles disconnected graphs, returning
a minimum spanning forest plus the component count.

```python
from kruskal_mst import kruskal_mst
mst, total, components = kruskal_mst(4, [(0,1,1),(1,2,2),(2,3,3),(0,3,10)])
```

Run `python demo.py`; tests in `tests/test_kruskal_mst.py`.

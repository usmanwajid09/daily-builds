# prim_mst

Prim's algorithm for a **minimum spanning tree** of an undirected
weighted graph: grow one tree by repeatedly adding the cheapest edge
from inside the tree to outside it (binary heap, O(E log V)). The
classic model for connecting sites with cable/roads/pipelines at
minimum total cost. Nodes are any hashable labels; standard library
only.

## Usage

```python
from prim_mst.prim_mst import prim_mst, minimum_spanning_forest

edges = [("A", "B", 4), ("A", "C", 2), ("B", "C", 1), ("B", "D", 5)]
total, chosen = prim_mst(edges, start="A")   # (8.0, [...3 edges...])

prim_mst(edges, num_nodes=5)                 # ValueError: disconnected
minimum_spanning_forest(edges, num_nodes=5)  # (8.0, [...], 2)
```

`prim_mst` raises `ValueError` for an empty/disconnected graph,
self-loops, non-finite weights, unhashable nodes, or integer nodes
outside `range(num_nodes)`. `minimum_spanning_forest` instead returns
one tree per component plus the component count.

## Demo

```bash
python prim_mst/demo.py
```

## Tests

```bash
python -m pytest tests/test_prim_mst.py -q
```

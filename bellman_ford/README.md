# bellman_ford

Bellman-Ford single-source shortest paths for directed graphs with
**negative edge weights** — the case Dijkstra cannot handle. Relaxes
every edge `n - 1` times (with early exit once converged), then one
extra pass detects a negative cycle reachable from the source and
raises `NegativeCycleError` (a `ValueError` carrying the cycle nodes).
Nodes are any hashable labels; unreachable nodes get distance
`math.inf`. Standard library only.

## Usage

```python
from bellman_ford.bellman_ford import bellman_ford, reconstruct_path, shortest_path

edges = [("s", "t", 6), ("s", "y", 7), ("t", "z", -4), ("y", "x", -3)]
distances, predecessors = bellman_ford(edges, "s")
distances["z"]                       # 2.0  (s -> t -> z)
reconstruct_path(predecessors, "s", "x")   # ['s', 'y', 'x']
shortest_path(edges, "s", "z")       # (2.0, ['s', 't', 'z'])

bellman_ford(edges, 0, num_nodes=5)  # integer nodes 0..4, isolated kept
```

Malformed edges, non-finite weights, unhashable nodes and
out-of-range integer nodes all raise `ValueError`. A negative cycle
in a component unreachable from the source is ignored.

## Demo

```bash
python bellman_ford/demo.py
```

## Tests

```bash
python -m pytest tests/test_bellman_ford.py -q
```

# dijkstra_pathfinder

Dijkstra shortest paths on weighted graphs, from scratch (binary heap,
standard library only). A graph is `{node: {neighbour: weight}}` or
`{node: [(neighbour, weight), ...]}`; `build_graph` makes one from
`(source, target, weight)` triples, optionally undirected.

## Usage

```python
from dijkstra_pathfinder.dijkstra_pathfinder import dijkstra, shortest_path

graph = {"A": {"B": 4, "C": 1}, "B": {"D": 1}, "C": {"B": 2, "D": 5}, "D": {}}
dijkstra(graph, "A")            # {'A': 0.0, 'B': 3.0, 'C': 1.0, 'D': 4.0}
shortest_path(graph, "A", "D")  # (4.0, ['A', 'C', 'B', 'D'])
```

Unreachable nodes get distance `math.inf` and an empty path. Negative,
non-finite or non-numeric weights, duplicate edges and references to
unknown nodes raise `ValueError` — Dijkstra is only correct with
non-negative weights, so bad input fails loudly.

## Demo

```bash
python dijkstra_pathfinder/demo.py
```

## Tests

```bash
python -m pytest tests/test_dijkstra_pathfinder.py -q
```

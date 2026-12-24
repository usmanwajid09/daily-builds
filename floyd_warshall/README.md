# floyd_warshall

Floyd-Warshall **all-pairs** shortest paths over an adjacency matrix
(`math.inf` = no edge), with negative weights allowed and negative
cycles reported via `NegativeCycleError` (a `ValueError`). The inner
relaxation is vectorised with numpy; a `next_hop` matrix records the
first step of each shortest path so any pair's route can be
reconstructed. Unreachable pairs stay at `inf` with next hop `-1`.

## Usage

```python
import math
from floyd_warshall.floyd_warshall import (
    floyd_warshall, from_edges, reconstruct_path, shortest_path)

dist, next_hop = floyd_warshall([
    [0, 3, math.inf],
    [math.inf, 0, -2],
    [5, math.inf, 0],
])
dist[0, 2]                          # 1.0  (0 -> 1 -> 2 beats no edge)
reconstruct_path(next_hop, 0, 2)    # [0, 1, 2]
shortest_path(dist, next_hop, 2, 1) # (8.0, [2, 0, 1])

graph = from_edges(3, [(0, 1, 3), (1, 2, -2), (2, 0, 5)])
```

Non-square, empty, NaN/`-inf`-containing or non-numeric matrices
raise `ValueError`; the input matrix is never modified. A positive
diagonal self-loop is ignored, a negative one is a negative cycle.

## Demo

```bash
python floyd_warshall/demo.py
```

## Tests

```bash
python -m pytest tests/test_floyd_warshall.py -q
```

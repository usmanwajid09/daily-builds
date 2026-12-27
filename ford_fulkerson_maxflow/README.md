# ford_fulkerson_maxflow

Maximum flow via Edmonds-Karp (Ford-Fulkerson with BFS augmenting paths on
a residual graph), plus minimum s-t cut extraction from the final residual.

## Run
```
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m ford_fulkerson_maxflow.demo
~/workspace/db-venv/bin/python -m pytest tests/test_ford_fulkerson_maxflow.py -q
```

## API
- `FordFulkerson(num_nodes)` (alias `MaxFlow`)
- `add_edge(u, v, capacity)` directed edge, capacity >= 0
- `max_flow(source, sink)` -> maximum flow value (recomputed each call)
- `min_cut(source, sink)` -> `(capacity, reachable_set, cut_edges)`
- `flow_on_edge(u, v)` flow from the most recent computation

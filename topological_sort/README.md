# topological_sort

Order tasks so every prerequisite runs first. The graph is a
dependency mapping `{node: [prerequisites]}`; nodes mentioned only as
prerequisites are included automatically. Ties break by first
appearance, so results are deterministic.

## API

- `topological_sort_kahn(graph)` — Kahn's algorithm (emit nodes whose
  prerequisites are all emitted).
- `topological_sort_dfs(graph)` — iterative DFS post-order.
- `dependency_levels(graph)` — layers that could run in parallel:
  level 0 has no prerequisites, level k depends only on earlier
  levels (and on at least one node in level k−1).
- `build_graph(edges)` — build the mapping from `(before, after)` pairs.
- `is_valid_order(graph, order)` — check a proposed ordering.
- `CycleError` — `ValueError` subclass raised by both sorts on a
  cycle; `.cycle` holds the offending loop, e.g. `a -> c -> b -> a`
  (each node depends on the next). Self-loops count as cycles.

Malformed graphs (non-dict, string prerequisites, unhashable nodes,
bad edges) raise `ValueError` with a specific message. Duplicate
prerequisites are de-duplicated.

## Demo

```bash
python topological_sort/demo.py
```

## Tests

```bash
python -m pytest tests/test_topological_sort.py -q
```

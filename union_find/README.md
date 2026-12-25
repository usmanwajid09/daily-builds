# union_find

Disjoint-set union (union-find) with path compression and union by
size: near-constant-time "same group?" queries, as used by Kruskal's
MST, connected components, and equivalence-class bookkeeping.
Elements can be any hashable objects.

## API

- `UnionFind(elements=None)` — optionally seed with elements.
- `add(x)` → True if new; `add_many(xs)` → count added.
- `UnionFind.from_pairs(pairs)` — build and union each pair.
- `find(x)` — group representative (compresses the path).
- `union(a, b)` → True if two groups merged, False if already one.
- `connected(a, b)`, `component(x)` (set copy), `components()`
  (list of sets, first-seen order), `size(x)`, `component_count()`.
- `len(uf)`, `x in uf`, iteration in insertion order.

Unknown elements raise `KeyError` (nothing is auto-created by
`find`/`union`, so typos surface) and unhashable elements raise
`TypeError`.

## Demo

```bash
python union_find/demo.py
```

## Tests

```bash
python -m pytest tests/test_union_find.py -q
```

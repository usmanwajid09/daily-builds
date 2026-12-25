# a_star_search

A* pathfinding on a grid of `0` (free) / `1` (obstacle) cells with
`(row, col)` coordinates. 4-directional movement costs 1 per step;
8-directional diagonals cost `sqrt(2)` and cannot cut corners past
obstacles. Heuristics: manhattan, euclidean, octile, or `auto`
(manhattan/octile by mode). Unreachable goals return `(None, inf)`.

## Usage

```python
from a_star_search.a_star_search import a_star, grid_from_strings

grid = grid_from_strings([
    ".....",
    ".###.",
    ".....",
])
path, cost = a_star(grid, (0, 0), (2, 4))                 # cost 6.0
path, cost = a_star(grid, (0, 0), (2, 4), diagonal=True)  # cheaper
path, cost = a_star([[0, 1, 0]], (0, 0), (0, 2))          # (None, inf)
```

Manhattan + diagonal movement is rejected (it overestimates and can
return suboptimal paths). Non-rectangular grids, cells other than
0/1, out-of-bounds or in-obstacle endpoints raise `ValueError`.

## Demo

```bash
python a_star_search/demo.py
```

## Tests

```bash
python -m pytest tests/test_a_star_search.py -q
```

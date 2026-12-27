# edit_distance_dp

Levenshtein edit distance by dynamic programming, with weighted
insert/delete/substitute costs, reconstruction of one optimal operation
sequence (`keep`/`substitute`/`delete`/`insert`), and a similarity ratio.

## Run
```
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m edit_distance_dp.demo
~/workspace/db-venv/bin/python -m pytest tests/test_edit_distance_dp.py -q
```

## API
- `edit_distance(a, b, insert_cost=1, delete_cost=1, substitute_cost=1)`
- `edit_operations(a, b, ...)` -> list of `(op, char_a, char_b)`; missing side is `None`
- `similarity_ratio(a, b)` -> float in [0, 1]
- `EditDistance(...)` reusable calculator with fixed costs

# misra_gries_topk

Misra-Gries heavy-hitters summary from scratch. Keeps at most `k`
counters: increment if tracked, claim a free slot, else decrement all
counters and drop zeros. After `n` items, every item with frequency
`> n/(k+1)` is tracked and estimates under-count by at most `n/(k+1)`
(never over-count). Same-`k` summaries merge. Standard library only.

## Usage

```python
from misra_gries_topk.misra_gries_topk import MisraGries

summary = MisraGries(k=10)
summary.update_many(["/home", "/home", "/search"])
print(summary.top(), summary.heavy_hitters(0.1))
```

API: `update`, `update_many`, `estimate`, `top`, `heavy_hitters`,
`merge`, `counters`, `total`, `error_bound`. Bad `k`, counts, phi,
unhashable items, and incompatible merges raise `ValueError`.

## Demo

```bash
python misra_gries_topk/demo.py
```

## Tests

```bash
python -m pytest tests/test_misra_gries_topk.py -v
```

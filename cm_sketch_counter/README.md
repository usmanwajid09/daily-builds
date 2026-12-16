# cm_sketch_counter

Count-Min Sketch from scratch: a `depth x width` counter table, one
seeded SHA-256 hash per row, estimate = row minimum. Estimates never
under-count and over-count by at most `epsilon*N` with probability
`1-delta` when sized via `from_error_bounds`. Supports conservative
update and merging compatible sketches (parallel shards). Standard
library only (`hashlib`, `math`).

## Usage

```python
from cm_sketch_counter.cm_sketch_counter import CountMinSketch

sketch = CountMinSketch.from_error_bounds(epsilon=0.001, delta=0.01)
sketch.add_many(["a", "b", "a"])
print(sketch.estimate("a"), sketch.total, sketch.error_bound())
```

API: `add`, `add_many`, `estimate`, `merge`, `error_bound`, `total`,
`width`/`depth`/`epsilon`/`delta`. Bad dimensions, counts, items, or
incompatible merges raise `ValueError`.

## Demo

```bash
python cm_sketch_counter/demo.py
```

## Tests

```bash
python -m pytest tests/test_cm_sketch_counter.py -v
```

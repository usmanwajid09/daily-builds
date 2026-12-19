# count_min_sketch

Approximate frequency counting for streams in fixed memory: a
`depth` × `width` counter table where each item hashes to one counter
per row. Estimates are the row minimum, so they never undercount;
collisions only inflate. Uses numpy.

## Usage

```python
from count_min_sketch.count_min_sketch import CountMinSketch

sketch = CountMinSketch.from_error(epsilon=0.001, delta=0.01)
# or CountMinSketch(width=2048, depth=5, seed=0)
for word in stream:
    sketch.update(word)            # count=, conservative= also supported
sketch.estimate("hello")           # >= true count
sketch.frequency("hello")          # estimated share of stream
sketch.merge(other_sketch)         # same width/depth/seed only
```

With width = ⌈e/ε⌉ and depth = ⌈ln(1/δ)⌉, the estimate exceeds the
true count by more than ε·total with probability at most δ.
`conservative=True` updates only raise the smallest counters, reducing
inflation of cold items that collide with hot ones.

Bad dimensions, non-positive counts, `None` items, ε/δ outside (0, 1),
and merging mismatched sketches raise `ValueError`.

## Demo

```bash
python count_min_sketch/demo.py
# or: python -m count_min_sketch.demo
```

## Tests

```bash
python -m pytest tests/test_count_min_sketch.py -q
```

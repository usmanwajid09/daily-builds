# Count Sketch

Streaming frequency estimation in fixed memory (Charikar, Chen &
Farach-Colton, 2002), implemented from scratch with numpy + stdlib only.

## What it does

Estimates how often each key occurs in a stream using a fixed
`depth x width` table instead of one counter per key. Estimates are
unbiased, support decrements (negative counts), and sketches from
parallel workers merge by adding their tables.

## How it works

1. Each of the `depth` rows hashes a key (deterministically, via
   blake2b) to a bucket and a random sign (+1/-1).
2. `update(key, count)` adds `sign * count` to that bucket in every row.
   Collisions from other keys add zero-mean noise thanks to the signs.
3. `estimate(key)` returns the median of `sign * counter` over rows —
   robust to unlucky collisions in any single row.
4. `merge(other)` adds two tables (same width/depth/seed required);
   `heavy_hitters(...)` ranks the seen keys by estimated frequency.

Keys may be `str`, `int`, or `tuple`. Seen keys are remembered only as
heavy-hitter candidates; the frequency table itself is fixed-size.

## Usage

```python
from count_sketch.count_sketch import CountSketch

sketch = CountSketch(width=1024, depth=5, seed=0)
sketch.update_many(stream_of_words)
sketch.update("rare_word", count=3)
print(sketch.estimate("rare_word"))
print(sketch.heavy_hitters(top_k=10))
combined = sketch.merge(other_worker_sketch)
```

Invalid shapes/seeds, zero or non-finite counts, unsupported key types,
and merging incompatible sketches raise `ValueError`.

## Run

```bash
python count_sketch/demo.py
python -m pytest tests/test_count_sketch.py -q
```

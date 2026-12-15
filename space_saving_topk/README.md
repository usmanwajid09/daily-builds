# space_saving_topk

Space-Saving heavy-hitters summary: track the most frequent items in a
stream with a fixed number of counters. New items evict the smallest
counter and inherit its count as an error bound, so every estimate
comes with a guarantee: true count is in `[estimate - error, estimate]`,
and any item more frequent than `total / capacity` is tracked.

## Usage

```python
from space_saving_topk.space_saving_topk import SpaceSaving

summary = SpaceSaving(capacity=50)
summary.add_many(event_keys)
for item, estimate, error in summary.top_k(10):
    print(item, estimate, "+/-", error)
summary.estimate("key-7")        # (estimate, error)
summary.heavy_hitters(0.01)      # items over 1% of the stream
summary.merge(other_shard)       # combine summaries
```

Invalid capacity/count/k/phi and unhashable items raise `ValueError`.

Run `python space_saving_topk/demo.py` for a Zipf-stream demo.

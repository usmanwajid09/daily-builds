# reservoir_sampler

Reservoir sampling: keep a uniform random sample of `k` items from a
stream of unknown length, in O(k) memory. Unweighted mode uses
Algorithm R; weighted mode uses A-Res (key `u ** (1/weight)`, keep the
`k` largest keys), so heavier items are sampled proportionally more.

## Usage

```python
from reservoir_sampler.reservoir_sampler import ReservoirSampler

sampler = ReservoirSampler(k=100, seed=42)
for event in event_stream:
    sampler.add(event)
sample = sampler.sample()          # 100 items, uniform over the stream
print(sampler.seen, sampler.inclusion_probability)

weighted = ReservoirSampler(k=10, seed=1, weighted=True)
weighted.add("vip", weight=50.0)
```

## API

- `ReservoirSampler(k, seed=None, weighted=False)`
- `add(item, weight=1.0)` / `add_many(items)`
- `sample()`, `seen`, `len(sampler)`, `is_full`, `inclusion_probability`
- `reset()`

Non-positive `k` or weights raise `ValueError`.

Run `python reservoir_sampler/demo.py` for a demo.

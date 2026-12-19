# reservoir_sampling

A uniform random sample of a stream of unknown length in one pass and
O(k) memory (Algorithm R): after `n` items, each seen item is in the
reservoir with probability exactly `k/n`. Also A-Res weighted
sampling, where inclusion probability is proportional to per-item
weights. Standard library only.

## Usage

```python
from reservoir_sampling.reservoir_sampling import (
    ReservoirSampler, WeightedReservoirSampler, reservoir_sample)

sampler = ReservoirSampler(k=100, seed=42)
for event in stream:            # stream is never stored
    sampler.add(event)
sampler.sample                  # list of up to 100 items
sampler.seen                    # items offered so far

reservoir_sample(range(10**6), k=5, seed=1)   # one-shot helper

weighted = WeightedReservoirSampler(k=10, seed=42)
weighted.add("important", weight=50.0)
weighted.add_many([("a", 1.0), ("b", 2.0)])
```

`k` must be a positive integer, weights positive and finite, items
non-`None`; violations raise `ValueError`. Passing a string/bytes as
the item iterable is rejected (it would sample characters/ints).

## Demo

```bash
python reservoir_sampling/demo.py
# or: python -m reservoir_sampling.demo
```

## Tests

```bash
python -m pytest tests/test_reservoir_sampling.py -q
```

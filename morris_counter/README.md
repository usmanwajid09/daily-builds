# morris_counter

Morris approximate counting from scratch. One counter stores an exponent
`X`, incremented with probability `a^-X` per event; the estimate
`(a^X - 1)/(a - 1)` is unbiased while `X` grows like `log_a(n)`.
`MorrisPlusCounter` averages `m` counters (variance / m);
`MorrisPlusPlusCounter` takes the median of `t` groups of `s` counters
(median trick). Seeded RNG for reproducibility. Standard library only.

## Usage

```python
from morris_counter.morris_counter import MorrisPlusPlusCounter

counter = MorrisPlusPlusCounter(s=25, t=21, seed=1)
counter.increment(100_000)
print(counter.estimate())
```

API: `MorrisCounter` (`state`, `increment`, `estimate`, `reset`),
`MorrisPlusCounter`, `MorrisPlusPlusCounter` (`group_estimates`).
Base <= 1, non-positive counts, and bad group sizes raise `ValueError`.

## Demo

```bash
python morris_counter/demo.py
```

## Tests

```bash
python -m pytest tests/test_morris_counter.py -v
```

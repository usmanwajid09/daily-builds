# quantile_sketch_gk

Greenwald-Khanna epsilon-approximate quantile sketch from scratch.
Tuples `(v, g, delta)` summarise the stream; periodic compression merges
a tuple into its successor when `g_i + g_{i+1} + delta_{i+1} <= 2*eps*n`,
keeping `O((1/eps) log(eps*n))` tuples. A phi-quantile query returns a
value whose true rank is within about `eps*n` of `phi*n`. Min and max
are exact. Standard library only (`bisect`, `math`).

## Usage

```python
from quantile_sketch_gk.quantile_sketch_gk import QuantileSketchGK

sketch = QuantileSketchGK(epsilon=0.01)
sketch.insert_many(range(10_000))
print(sketch.median(), sketch.quantile(0.99), sketch.summary_size)
```

API: `insert`, `insert_many`, `quantile`, `median`, `min_value`,
`max_value`, `estimate_rank`, `count`, `summary_size`, `tuples`.
Bad epsilon/phi, non-finite values, and empty-sketch queries raise
`ValueError`.

## Demo

```bash
python quantile_sketch_gk/demo.py
```

## Tests

```bash
python -m pytest tests/test_quantile_sketch_gk.py -v
```

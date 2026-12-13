# ftrl_optimizer

FTRL-Proximal online logistic regression (McMahan et al., 2013): per-coordinate
adaptive learning rates plus an L1 penalty that sets uninformative weights to
exactly zero. Train online with `partial_fit` on single samples or mini-batches,
or `fit(X, y, epochs=...)` for repeated passes. `sparsity()` reports the
fraction of zero weights.

## Run

```bash
python ftrl_optimizer/demo.py
python -m pytest tests/test_ftrl_optimizer.py -q
```

## Example output

```
updates seen: 2000
weights: [ 2.059  0.     0.    -1.603  0.     0.    -0.085  0.     0.     0.   ]
sparsity (exact zeros): 70%
train acc=0.811 test acc=0.805
```

Only features 0 and 3 truly drive the label, and L1 prunes the rest.

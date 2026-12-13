# online_newton_step

Online Newton Step (Hazan et al., 2007) for logistic loss: a second-order
online algorithm that accumulates gradient outer products in a matrix `A`
and steps along `A^-1 g`, with the inverse maintained by the
Sherman-Morrison rank-1 update (O(d^2) per sample). Weights are projected
onto a ball of the given `radius`. Train online with `partial_fit` or
repeated passes with `fit(X, y, epochs=...)`.

## Run

```bash
python online_newton_step/demo.py
python -m pytest tests/test_online_newton_step.py -q
```

## Example output

```
updates seen: 3000
true weights:    [ 1.5 -2.  0.  1. ]
learned weights: [ 1.539 -1.962  0.013  0.978] intercept: 0.247
train acc=0.817 test acc=0.807
```

A single streaming pass recovers weights close to the truth.

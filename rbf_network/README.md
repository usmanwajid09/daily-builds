# rbf_network

A **Radial Basis Function network** classifier, built from scratch with
numpy only — a classic shallow model with one hidden layer of Gaussian
bumps and a closed-form linear readout.

## What it does

- **k-means** (`kmeans`): Lloyd's algorithm with k-means++ seeding and
  re-seeding of empty clusters; finds the RBF centres.
- **Gaussian widths**: each centre's width is its distance to the
  nearest other centre (scaled by `width_scale`), so bumps overlap
  sensibly without hand-tuning.
- **Ridge readout**: hidden activations `φ_j(x) = exp(−||x − c_j||² /
  2σ_j²)` plus a bias term, mapped to one-hot class targets by ridge
  regression solved in closed form — no iterative training.
- **Prediction**: argmax of the class scores.

## How to run

```bash
python rbf_network/demo.py
python -m pytest tests/test_rbf_network.py -v
```

## Example output

```
Train: (300, 2), test: (150, 2) (3 blobs, chance = 33%)
Centres found: (12, 2)
Widths: min 1.101, mean 1.239, max 1.430
Train accuracy: 0.987
Test accuracy:  0.993
Nearest-centroid baseline test accuracy: 0.987
First 5 test points (true -> predicted -> scores):
  true=1  pred=1  scores=[-0.04, +0.95, +0.05]
  ...
```

## Notes

- `fit` raises `ValueError` for a single class, fewer samples than
  centres, or non-finite input; `predict` before `fit` raises
  `ValueError`.
- More centres fit finer structure but cost more; `ridge` controls
  readout shrinkage.

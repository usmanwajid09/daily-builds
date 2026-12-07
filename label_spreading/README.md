# Label Spreading, from scratch

Semi-supervised learning for when labels are scarce: build a similarity
graph over *all* points (labelled and unlabelled, marked `-1`), then
let labels diffuse along the graph. With affinity `W`, degree matrix
`D`, and symmetric normalisation `S = D^-1/2 W D^-1/2` (i.e. `I` minus
the normalised graph Laplacian), iterate

```
F <- alpha * S @ F + (1 - alpha) * Y
```

where `Y` is the one-hot matrix of given labels. This is Zhou et al.'s
label *spreading*: labelled points are only soft-clamped through the
`(1 - alpha) Y` term, so a mislabelled point surrounded by the other
class can be overruled — unlike label *propagation*, which hard-clamps
them every iteration. `alpha` near 1 trusts the graph, near 0 trusts
the given labels.

Affinities: full RBF (`exp(-gamma ||x_i - x_j||^2)`), kNN graph
(symmetrised), or a precomputed affinity matrix.

## Usage

```python
from label_spreading import LabelSpreading

y = np.array([0, -1, -1, 1, -1, ...])   # -1 = unlabelled
model = LabelSpreading(alpha=0.8, kernel="knn", n_neighbors=7)
pred = model.fit_predict(X, y)          # label for every point
model.label_distributions_              # soft assignments, rows sum to 1
```

## Run

```bash
python -m label_spreading.demo
python -m pytest tests/test_label_spreading.py -q
```

The demo labels only 10 of 300 two-moons points and reports accuracy
on the rest for both graph types.

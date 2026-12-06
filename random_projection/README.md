# Random Projection, from scratch

Gaussian random projection and sparse (Achlioptas) random projection —
dimensionality reduction with numpy only, no scikit-learn.

## What it does

A random matrix `R` (shape `(n_components, n_features)`) maps data `X` to
`X @ R.T`. With the right scaling the expected squared length of every
vector is preserved, so pairwise distances are approximately preserved
too:

- **Gaussian**: entries drawn from `N(0, 1 / n_components)`.
- **Sparse (Achlioptas)**: entries are `+sqrt(s / n_components)` with
  probability `1 / (2s)`, `-sqrt(s / n_components)` with probability
  `1 / (2s)`, and `0` otherwise (`s = 3` by default, or `s = 1 / density`).
  About two thirds of the entries are zero, so the projection is much
  cheaper than the dense Gaussian one.

The Johnson–Lindenstrauss lemma says: any set of `n` points can be
embedded into `O(log(n) / eps^2)` dimensions while keeping every pairwise
distance within a factor of `(1 ± eps)`.

`johnson_lindenstrauss_min_dim(n_samples, eps)` returns that bound:
`ceil(4 * ln(n) / (eps^2 / 2 - eps^3 / 3))`. Note the bound is
conservative — for 500 points and `eps = 0.3` it gives 691, more than the
original 100 dimensions, so in practice far fewer dimensions still work
well; the bound is a guarantee, not a recommendation.

## Usage

```python
from random_projection.projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
    johnson_lindenstrauss_min_dim,
)

k = johnson_lindenstrauss_min_dim(500, 0.3)   # 691
Z = GaussianRandomProjection(n_components=k, random_state=0).fit_transform(X)
Z = SparseRandomProjection(n_components=k, random_state=0).fit_transform(X)
```

## How to run

```bash
python random_projection/demo.py
python -m pytest tests/test_random_projection.py -v
```

## Example output

```
Samples: 500, original dims: 100, eps: 0.3
Johnson-Lindenstrauss min dim for eps=0.3: 691
Gaussian: projected shape (500, 691)
  max relative distance error: 0.0910
  mean relative distance error: 0.0212
Sparse (Achlioptas): projected shape (500, 691)
  max relative distance error: 0.1166
  mean relative distance error: 0.0214
```

Even at the JL bound, the mean relative distortion of pairwise distances
is only ~2% for both projectors.

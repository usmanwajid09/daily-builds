# Canonical Correlation Analysis

Canonical Correlation Analysis (CCA) for two views of the same samples,
implemented from scratch with numpy only.

CCA finds linear combinations of each view whose correlation is maximised.
It whitens each view's covariance (via eigendecomposition, with a small
ridge `reg` for stability) and takes the SVD of the whitened
cross-covariance. The result is a pair of canonical variates per component
whose correlation is reported as `canonical_correlations_`.

## How to run

```bash
python canonical_correlation/demo.py
```

## Example output

```
Canonical Correlation Analysis (2 components)
Samples: 300, X features: 4, Y features: 3
Canonical correlations: [0.959, 0.91]
Mean held-out-style score (train canonical variates): 0.934
Correlation of 1st canonical variate pair: 0.959
Correlation of 2nd canonical variate pair: 0.910
Correlation between raw X[:, 0] and Y[:, 0] (for comparison): 0.924
```

## Usage

```python
from canonical_correlation.model import CanonicalCorrelationAnalysis

model = CanonicalCorrelationAnalysis(n_components=2).fit(X, Y)
X_c, Y_c = model.transform(X, Y)
print(model.canonical_correlations_)
print(model.score(X, Y))
```

## Tests

```bash
pytest tests/test_canonical_correlation.py
```

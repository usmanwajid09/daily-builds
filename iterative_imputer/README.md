# Iterative (MICE-style) imputer, from scratch

Iterative missing-value imputation — no scikit-learn, just numpy. It
starts from a column-mean fill, then repeatedly cycles through the
columns that contain missing values: each column is regressed (ridge)
on all the other columns using the rows where it is observed, and its
missing entries are replaced by the regression predictions. The cycle
repeats until the imputations stop changing (`tol`) or `max_iter` is
reached. The fitted per-column models are kept, so `transform` can
impute new data with the same recipe.

## Why

Mean imputation throws away the relationships between columns. When
features are correlated — and in real data they usually are — a
regression can predict a missing value far better than the column
average, which matters for every downstream model trained on the
filled data.

## Usage

```bash
pip install -r requirements.txt
python iterative_imputer/demo.py
```

```python
from iterative_imputer.model import IterativeImputer

imputer = IterativeImputer(max_iter=10, tol=1e-3, alpha=1.0)
X_filled = imputer.fit_transform(X_with_nans)
X_new_filled = imputer.transform(X_new_with_nans)
```

## Demo output (seed 42 / 7)

300 rows, 3 correlated features, 20% of entries masked at random:

```
Shape: (300, 3), missing entries: 191 (21.2%)
Imputation rounds run: 10 (max_iter=10)
Iterative imputation RMSE on masked entries: 0.5716
Mean imputation RMSE on masked entries: 1.3863
Improvement over mean imputation: 58.8%
Columns with missing values: [0, 1, 2]
First 5 imputed rows:
[[0.305, 1.28, 1.843], [-1.04, -1.752, -3.081], [1.278, 1.119, 2.506], [0.941, 0.555, 1.182], [-1.951, -1.598, -3.867]]
```

## Run tests

```bash
python -m pytest tests/test_iterative_imputer.py -v
```

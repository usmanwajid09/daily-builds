# Permutation importance, from scratch

Permutation feature importance for any fitted model with a `predict`
method — no scikit-learn, just numpy. Shuffle one feature at a time and
measure how much the score drops versus the unshuffled baseline: the
bigger the drop, the more the model relies on that feature. Each feature
is shuffled `n_repeats` times with a seeded RNG, so you get a mean and a
standard deviation per feature instead of a single noisy number.

- `permutation_importance(model, X, y, scoring=None, n_repeats=5,
  random_state=None, feature_names=None)` — returns a
  `PermutationImportanceResult` with `importances` (shape
  `(n_features, n_repeats)`), `importances_mean`, `importances_std`,
  `baseline_score`, and `feature_names`.
- `rank_features(result)` — feature indices sorted by descending mean
  importance.
- Scoring: `None` auto-picks accuracy when `y` looks like class labels
  and R² otherwise; or pass `"accuracy"`, `"r2"`,
  `"neg_mean_squared_error"`, or any callable `(model, X, y) -> float`.
- Importance for feature j = baseline score − mean score after shuffling
  column j.

## Why

It is model-agnostic (works with any `predict`), needs no retraining, and
the repeats give an uncertainty estimate — a feature whose importance is
0.01 ± 0.02 is noise, one at 0.37 ± 0.03 is not.

## Usage

```bash
pip install -r requirements.txt
python permutation_importance/demo.py
```

```python
from permutation_importance import permutation_importance, rank_features

result = permutation_importance(model, X, y, n_repeats=10, random_state=0)
print(result.baseline_score)      # score on the unshuffled data
print(result.importances_mean)    # mean drop per feature
print(rank_features(result))      # indices, most important first
```

The demo builds a synthetic dataset where only feature 0 drives the label
(`y = 1` if `x0 + noise > 0`; features 1–4 are pure noise), fits a tiny
nearest-centroid classifier defined inside `demo.py`, and runs permutation
importance with 10 repeats.

## Demo output

```
Samples: 400, features: 5
Baseline accuracy: 0.8725
Feature x0: importance 0.3748 +/- 0.0285
Feature x1: importance 0.0193 +/- 0.0062
Feature x2: importance 0.0075 +/- 0.0025
Feature x3: importance 0.0008 +/- 0.0042
Feature x4: importance 0.0010 +/- 0.0032
Features ranked by importance: [0, 1, 2, 4, 3]
Most important feature: x0
```

Feature 0's importance (0.3748) is ~19× the next-best feature (0.0193) —
the method cleanly separates the real signal from the noise.

## Run tests

```bash
python -m pytest tests/test_permutation_importance.py -q
```

19 tests: informative feature ranks first, noise features near zero,
shapes, std ≥ 0, baseline is a float, validation errors (no `predict`,
X/y mismatch, non-2D X, `n_repeats=0`, unknown scoring), custom callable
scoring, seed reproducibility, `feature_names` storage, descending
`rank_features` order, and regression defaults (R² / neg-MSE).

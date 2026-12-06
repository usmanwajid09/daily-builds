# Decision Stump, from scratch

A decision stump is a decision tree with exactly one split: it picks
one feature and one threshold, sends every sample left
(`x[feature] <= threshold`) or right, and predicts the majority class
on each side. The split is the one that minimises the weighted
impurity of the two sides, measured by Gini impurity
(`1 - sum p^2`) or entropy (`-sum p log2 p`). Candidate thresholds
are the midpoints between sorted unique values of each feature; ties
are broken by the lowest feature index, then the lowest threshold.

If no feature yields a valid split (every feature constant), the stump
falls back to predicting the global majority class, with
`threshold_` set to `None`.

## Why a stump is a useful weak learner

On its own a stump is barely better than chance on most real
problems — and that is the point. Boosting algorithms such as
AdaBoost build a strong classifier out of many weak learners: each
stump fixes some of the mistakes of the ones before it, and the
weighted vote of hundreds of one-split trees can match far more
complex models. A stump is also fast to train (one pass over
features × candidate thresholds), trivially interpretable (a single
"if x0 <= 0.5 then class 0 else class 1" rule), and a good sanity
check: if a stump already separates your data, the problem is easy.

## Usage

```python
from decision_stump import DecisionStump

stump = DecisionStump(criterion="gini")  # or "entropy"
stump.fit(X_train, y_train)
print(stump.feature_index_, stump.threshold_)  # the chosen split
print(stump.score(X_test, y_test))             # accuracy
print(stump.predict_proba(X_test))             # per-side class proportions
```

## Run

```bash
pip install -r requirements.txt
python -m decision_stump.demo
python -m pytest tests/test_decision_stump.py -q
```

The demo generates points where the label is 1 when `x0 > 0.5`
(with 5% label noise) and `x1` is pure noise, then fits a stump
with each criterion. The stump should ignore the noise feature,
split `x0` near 0.5, and score well on held-out data.

## Example output

```text
criterion: gini
  chosen feature: 0
  threshold: 0.4998
  left class: 0, right class: 1
  weighted impurity: 0.0673
  train accuracy: 0.9650
  test accuracy: 1.0000
criterion: entropy
  chosen feature: 0
  threshold: 0.4998
  left class: 0, right class: 1
  weighted impurity: 0.2161
  train accuracy: 0.9650
  test accuracy: 1.0000
```

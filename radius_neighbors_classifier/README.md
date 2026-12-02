# Radius Neighbours Classifier

Radius-based neighbours classifier, implemented from scratch with numpy
only.

Unlike k-NN, the neighbourhood is defined by a fixed radius instead of a
fixed count: a query point is classified by the training points within
`radius` of it. Supports uniform voting or distance-weighted voting
(1 / distance). A query point with no neighbour inside the radius gets
`outlier_label` (or the majority training class when `outlier_label` is
None), which makes the classifier honest about points far from anything it
has seen instead of forcing a nearest-neighbour guess.

## How to run

```bash
python radius_neighbors_classifier/demo.py
```

## Example output

```
Radius Neighbours Classifier (radius=1.5, distance-weighted)
Train samples: 144, test samples: 36
Classes: [0, 1, 2]
Test accuracy: 1.000
Prediction for far-away point [100, 100]: [0] (outlier label)
Prediction for point near blob 0: [0]
Probabilities near blob 0: [1.0, 0.0, 0.0]
```

## Usage

```python
from radius_neighbors_classifier.model import RadiusNeighborsClassifier

model = RadiusNeighborsClassifier(radius=1.5, weights="distance",
                                  outlier_label=0).fit(X_train, y_train)
print(model.predict(X_test))
print(model.predict_proba(X_test))
print(model.score(X_test, y_test))
```

## Tests

```bash
pytest tests/test_radius_neighbors_classifier.py
```

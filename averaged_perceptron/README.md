# Averaged Perceptron, from scratch

Multiclass perceptron: one weight vector per class, predict the
highest-scoring class, and on a mistake add the example to the true
class's weights and subtract it from the predicted class's (binary
problems are the two-class case). The twist is *averaging*: instead of
keeping only the final weights — hostage to the last few noisy
examples — the model averages the weight vector over every training
step (Freund & Schapire). The averaged weights are much more stable
and tend to sit near the middle of the separating margin, SVM-style,
at perceptron cost.

`margins(X, y)` returns, per sample, the true-class score minus the
best other score (positive iff correctly classified); `margin_` is
its minimum on the training set.

## Usage

```python
from averaged_perceptron import AveragedPerceptron

clf = AveragedPerceptron(eta0=1.0, max_iter=50, random_state=0)
clf.fit(X_train, y_train)
clf.predict(X_test)
clf.decision_function(X_test)   # per-class scores
clf.margins(X_test, y_test)
clf.score(X_test, y_test)
```

## Run

```bash
python -m averaged_perceptron.demo
python -m pytest tests/test_averaged_perceptron.py -q
```

The demo trains on three separable blobs and prints accuracy, update
count, and training margins.

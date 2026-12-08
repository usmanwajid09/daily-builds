# Huber Classifier

Linear classifier trained by SGD on the **modified Huber loss**:
0 for margin ≥ 1, `(1-m)²` for −1 ≤ m < 1, `−4m` for m < −1.
Smooth near the margin and linear for badly misclassified points, so
outliers do not dominate as they would under squared loss.

- Binary and multiclass (one-vs-rest), internal feature standardisation,
  L2 regularisation (`alpha`), decaying learning rate.
- API: `fit`, `predict`, `decision_function`, `score`, plus the standalone
  `modified_huber_loss(margin)` helper.
- Run: `python huber_classifier/demo.py` · Tests: `pytest tests/test_huber_classifier.py`

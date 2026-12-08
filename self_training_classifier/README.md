# Self-Training Classifier

Semi-supervised learning: train on the few labelled points, pseudo-label
unlabelled points the model is confident about (`threshold`), retrain, and
repeat. Base estimator is a nearest-centroid classifier or one-vs-rest
logistic regression.

- Usage: `fit(X, y)` with `y == -1` for unlabelled rows, or
  `fit(X_labelled, y_labelled, X_unlabelled=...)`.
- Attributes: `n_pseudo_labelled_`, `pseudo_label_counts_`, `n_iter_`.
- Run: `python self_training_classifier/demo.py` · Tests: `pytest tests/test_self_training_classifier.py`

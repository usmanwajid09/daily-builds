# Nearest Centroid Classifier

Classifies by distance (euclidean/manhattan) to each class mean, with optional soft-threshold shrinkage of centroids toward the overall mean; probabilities are a softmax over negative distances.

- Run: `python nearest_centroid_classifier/demo.py` · Tests: `pytest tests/test_nearest_centroid_classifier.py`

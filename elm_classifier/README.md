# ELM Classifier

An **Extreme Learning Machine** classifier (numpy only — no sklearn):
a single-hidden-layer network whose hidden weights are drawn at random
and never trained. Only the output weights are learned, by ridge
regression from the hidden activations to the one-hot class labels.
Training is a single closed-form linear solve — no backpropagation,
no epochs — yet the random tanh features make well-separated classes
linearly separable in hidden space.

## How it works

1. Standardise the features (z-score, using training mean/std).
2. Project into a random hidden layer: `H = tanh(X @ W + b)` with
   `W ~ N(0, 1/sqrt(n_features))`, `b ~ U(-1, 1)` — fixed after
   initialisation (`random_state` makes it reproducible).
3. Solve the ridge readout in closed form:
   `beta = (HᵀH + alpha·I)⁻¹ HᵀY`, where `Y` is the one-hot label matrix.
4. Predict by argmax over the readout scores; `predict_proba` applies
   a softmax to the scores. Activations: `tanh` (default), `sigmoid`,
   `relu`. Larger `alpha` shrinks the readout weights towards zero.

## How to run

```bash
python elm_classifier/demo.py
```

The demo trains on 450 synthetic 2-D blob points (150 per class,
3 well-separated Gaussian clusters) and tests on 180 fresh points.

## Example output

```
ELM classifier: 100 hidden tanh units, ridge alpha=1.0
Train: 450 samples, Test: 180 samples, 3 classes
Train accuracy: 1.0000 (450/450)
Test accuracy:  1.0000 (180/180)

Per-class test accuracy:
  class 0: 1.0000 (60/60 correct)
  class 1: 1.0000 (60/60 correct)
  class 2: 1.0000 (60/60 correct)

Confusion counts (rows = true, cols = predicted):
        pred 0  pred 1  pred 2
  true 0:    60       0       0
  true 1:     0      60       0
  true 2:     0       0      60

Example probabilities (first 3 test points):
  point 0 (true 0): 0.582 0.209 0.209 -> predicted 0
  point 1 (true 0): 0.579 0.209 0.211 -> predicted 0
  point 2 (true 0): 0.577 0.211 0.212 -> predicted 0
```

## Tests

```bash
python -m pytest tests/test_elm_classifier.py
```

13 tests, all passing — fit/predict shapes, accuracy ≥ 0.95 on easy
blobs, `predict_proba` rows summing to 1, ridge-alpha shrinkage,
unfitted-predict errors, input-validation errors, reproducibility
with a fixed seed, and string labels / other activations.

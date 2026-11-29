# SGD classifier, from scratch

A stochastic gradient descent classifier — no scikit-learn, just numpy.
Supports log loss (logistic regression) and hinge loss (linear SVM),
L2 regularisation, constant or inverse-scaling learning-rate schedules,
and mini-batch updates. Binary problems use one weight vector;
multi-class problems use one-vs-rest. `partial_fit` adds true online
learning, one batch at a time.

## Why

SGD is the workhorse behind large-scale linear models: it trains on
mini-batches instead of the whole dataset, so it scales to data that
does not fit in memory, and `partial_fit` lets it keep learning from a
stream. Log loss gives calibrated probabilities; hinge loss gives the
max-margin SVM decision boundary.

## Usage

```bash
pip install -r requirements.txt
python sgd_classifier/demo.py
```

```python
from sgd_classifier.model import SGDClassifier

model = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=30,
                      batch_size=32, random_state=0)
model.fit(X_train, y_train)
model.predict(X_test)        # class labels
model.predict_proba(X_test)  # probabilities (log loss only)
```

## Demo output (seed 42)

```
Loss: log_loss
  Train size: 320, test size: 80
  Final training loss: 0.1527
  Test accuracy: 1.000
  Mean P(class 1) on test: 0.514
  Weights: [1.834, 3.485], intercept: 0.095
  First 5 predictions: [0, 1, 0, 0, 0]
  First 5 true labels: [0, 1, 0, 0, 0]
Loss: hinge
  Train size: 320, test size: 80
  Final training loss: 0.1017
  Test accuracy: 1.000
  Weights: [1.735, 3.405], intercept: 0.161
  First 5 predictions: [0, 1, 0, 0, 0]
  First 5 true labels: [0, 1, 0, 0, 0]
Online (partial_fit) test accuracy: 0.988
```

## Run tests

```bash
python -m pytest tests/test_sgd_classifier.py -v
```

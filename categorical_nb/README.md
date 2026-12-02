# Categorical Naive Bayes

Categorical Naive Bayes classifier for discrete/categorical features,
implemented from scratch with numpy only.

Each feature is assumed to take a small number of integer categories
(0, 1, ..., n_categories - 1). Class-conditional feature probabilities are
estimated with Laplace (additive) smoothing, so a category never seen with
a class still gets a small non-zero probability instead of zeroing out the
whole prediction. Unseen categories at predict time are handled the same
way. Supports multi-class problems, explicit `n_categories` (inferred from
the data otherwise), optional uniform priors, and `predict_proba`.

## How to run

```bash
python categorical_nb/demo.py
```

## Example output

```
Categorical Naive Bayes (Laplace smoothing, alpha=1.0)
Train samples: 160, test samples: 40
Classes: [0, 1]
Test accuracy: 0.900
Mean predicted probability of the true class: 0.858
First 5 test predictions: [1, 0, 1, 0, 0]
First 5 true labels:      [1, 1, 1, 0, 0]
First prediction probabilities: [0.115, 0.885]
```

## Usage

```python
from categorical_nb.model import CategoricalNB

model = CategoricalNB(alpha=1.0).fit(X_train, y_train)
print(model.predict(X_test))
print(model.predict_proba(X_test))
print(model.score(X_test, y_test))
```

## Tests

```bash
pytest tests/test_categorical_nb.py
```

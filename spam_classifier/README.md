# spam_classifier

Naive Bayes spam / ham classifier for short text messages. A
multinomial Naive Bayes model with Laplace smoothing, trained on a
built-in set of 16 labelled SMS-style messages and evaluated on
8 held-out messages.

## Usage

```python
from spam_classifier.model import train_default

clf = train_default()
print(clf.predict("You have won a free cash prize, click now"))  # 'spam'
print(clf.predict("See you at the meeting tomorrow"))            # 'ham'
print(clf.predict_proba("free prize click now"))  # {'ham': ..., 'spam': ...}
```

`fit()` only accepts the labels `'spam'` and `'ham'`, and raises
`ValueError` for empty or mismatched training data. Predicting
before fitting raises `ValueError`.

## Demo

```bash
python spam_classifier/demo.py
```

Example output:

```
training messages: 16
held-out test messages: 8
held-out accuracy: 100.00%
spam  p(spam)=1.000  'Congratulations! Claim your free cash prize now'
 ham  p(spam)=0.010  'See you at the meeting tomorrow morning'
```

## Tests

```bash
python -m pytest tests/test_spam_classifier.py -q
```

12 tests: tokenisation, spam/ham predictions, held-out accuracy,
probability normalisation, and input validation.

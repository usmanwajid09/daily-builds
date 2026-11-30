# emotion_classifier

Emotion classifier for short texts: joy, anger, sadness, fear.
Combines a hand-built emotion lexicon with a multinomial Naive
Bayes classifier (Laplace smoothing) trained on 20 built-in
example sentences, evaluated on 8 held-out sentences.

## Usage

```python
from emotion_classifier.model import train_default, lexicon_scores

clf = train_default()
print(clf.predict("I am so happy and thrilled today"))  # 'joy'
print(clf.predict_proba("I feel sad and lonely"))  # {'joy': ..., ...}
print(lexicon_scores("happy and delighted"))  # {'joy': 2, 'anger': 0, ...}
```

When the lexicon signal is clear (one emotion with at least 2
lexicon words, strictly more than any other), `predict()` trusts
the lexicon; otherwise it uses the Naive Bayes scores. `fit()`
raises `ValueError` for labels outside joy/anger/sadness/fear.

## Demo

```bash
python emotion_classifier/demo.py
```

Example output:

```
training sentences: 20
held-out test sentences: 8
held-out accuracy: 100.00%
joy      p=0.939  'I am so happy and thrilled about this wonderful news'
anger    p=0.938  'He shouted in rage, furious and mad at the insult'
sadness  p=0.949  'Tears fell as I felt sad and lonely all night'
fear     p=0.989  'I was scared and trembling in the dark, afraid and nervous'
```

## Tests

```bash
python -m pytest tests/test_emotion_classifier.py -q
```

13 tests: tokenisation, lexicon counts, one prediction per
emotion, held-out accuracy, probability normalisation, and
input validation.

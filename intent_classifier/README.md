# intent_classifier

A small chatbot intent classifier: TF-IDF features plus multinomial
Naive Bayes, both implemented from scratch with numpy (no
scikit-learn). It recognises five intents — `greeting`, `order_status`,
`refund`, `hours`, `goodbye` — from a built-in set of 40 example
utterances, and can be retrained on custom examples.

## How it works

- **Tokeniser**: lower-cased word tokens (letters, digits, apostrophes).
- **TF-IDF**: smoothed IDF, `log((N + 1) / (df + 1)) + 1`, with
  L2-normalised document vectors.
- **Naive Bayes**: each intent is a distribution over vocabulary terms
  with Laplace smoothing (`alpha=1.0`). Prediction picks the intent
  with the highest log posterior; `predict_proba()` returns a softmax
  over the log posteriors, so the probabilities sum to 1.

## Usage

```python
from intent_classifier.classifier import predict, predict_proba, train

predict("where is my order")          # 'order_status'
predict_proba("i want a refund")
# {'goodbye': 0.01, 'greeting': 0.01, 'hours': 0.02,
#  'order_status': 0.08, 'refund': 0.88}

# Train on your own examples:
custom = train({"greeting": ["hey", "morning"], "goodbye": ["bye", "later"]})
custom.predict("hey there")
```

`predict()` on empty text raises `ValueError`; training with an
unknown intent label or mismatched texts/labels raises `ValueError`.

## Demo

```bash
python intent_classifier/demo.py
```

Example output:

```
Trained on 40 examples across 5 intents.
Training accuracy: 1.000

'hello there'                          -> greeting     (0.49)
'where is my package'                  -> order_status (0.54)
'i want my money back please'          -> refund       (0.48)
'what time do you close today'         -> hours        (0.54)
'thanks, goodbye'                      -> goodbye      (0.45)
'hi, can you track my delivery'        -> order_status (0.27)
```

## Tests

```bash
python -m pytest tests/test_intent_classifier.py -v
```

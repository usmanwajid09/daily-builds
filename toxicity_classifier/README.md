# Toxicity Classifier

Labels a comment **toxic** or **non-toxic** and reports a severity score
(the toxic-class probability) plus per-category flags for **insult**,
**profanity** and **threat**, based on a built-in lexicon.

- **Classifier**: multinomial Naive Bayes with Laplace smoothing,
  implemented by hand with numpy (no sklearn). `with_default_data()`
  returns a classifier pre-trained on a built-in 24-example labelled
  corpus (12 toxic / 12 non-toxic); `fit()` accepts any training set.
- **Categories**: a comment is flagged for a category when it contains
  a lexicon word for it; the matched words are listed in the result.
- **Severity**: the toxic-class probability (0–1); ≥ 0.5 means toxic.

## How to run

```bash
python toxicity_classifier/demo.py
```

## Example output

```
Text: 'you are a stupid idiot'
  Label: toxic (toxic prob: 0.9970, severity: 0.9970)
  Categories: insult=True profanity=False threat=False
  Matched words: ['idiot', 'stupid']  (expected toxic) OK

Text: 'i will kill you'
  Label: toxic (toxic prob: 0.9728, severity: 0.9728)
  Categories: insult=False profanity=False threat=True
  Matched words: ['kill']  (expected toxic) OK

Text: 'this is a damn stupid idea'
  Label: toxic (toxic prob: 0.9264, severity: 0.9264)
  Categories: insult=True profanity=True threat=False
  Matched words: ['damn', 'stupid']  (expected toxic) OK

Text: 'thank you for the great help'
  Label: non-toxic (toxic prob: 0.0615, severity: 0.0615)
  Categories: insult=False profanity=False threat=False
  Matched words: none  (expected non-toxic) OK

Text: 'great work on the project team'
  Label: non-toxic (toxic prob: 0.0054, severity: 0.0054)
  Categories: insult=False profanity=False threat=False
  Matched words: none  (expected non-toxic) OK

Text: 'have a lovely day'
  Label: non-toxic (toxic prob: 0.1569, severity: 0.1569)
  Categories: insult=False profanity=False threat=False
  Matched words: none  (expected non-toxic) OK

Accuracy on 6 samples: 6/6 = 1.000
Training-set accuracy: 24/24 = 1.000
```

## Tests

```bash
python -m pytest tests/test_toxicity_classifier.py
```

13 tests, all passing.

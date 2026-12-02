# Paraphrase Detector

Decides whether two texts are paraphrases of each other, using three
complementary signals combined into one score:

- **TF-IDF cosine similarity** — term-weighted overlap (IDF learned with
  `fit()` on a corpus, or a default IDF for unseen words).
- **Token overlap** — Jaccard similarity of the two word sets.
- **Word order** — longest-common-subsequence ratio over the token streams,
  which catches reordered or lightly edited copies.

Combined score = 0.5 × TF-IDF cosine + 0.3 × token overlap + 0.2 × word
order (weights are configurable, must sum to 1). The verdict is
"paraphrase" (score ≥ threshold, default 0.40), "possibly related"
(≥ 0.25) or "not a paraphrase". Pure Python + numpy; TF-IDF is
implemented by hand, no sklearn.

## How to run

```bash
python paraphrase_detector/demo.py
```

## Example output

```
A: The cat sat on the mat all afternoon.
B: The cat sat on the mat all afternoon.
  TF-IDF cosine: 1.0000, token overlap: 1.0000, word order: 1.0000
  Combined score: 1.0000 -> paraphrase (expected paraphrase: True) OK

A: The quick brown fox jumps over the lazy dog.
B: A fast brown fox leaps over the lazy dog.
  TF-IDF cosine: 0.6188, token overlap: 0.5455, word order: 0.6667
  Combined score: 0.6064 -> paraphrase (expected paraphrase: True) OK

A: Machine learning models need large amounts of training data.
B: Training a machine learning model requires lots of data.
  TF-IDF cosine: 0.4974, token overlap: 0.3846, word order: 0.4444
  Combined score: 0.4530 -> paraphrase (expected paraphrase: True) OK

A: The quick brown fox jumps over the lazy dog.
B: Quantum computers use qubits to solve problems faster.
  TF-IDF cosine: 0.0000, token overlap: 0.0000, word order: 0.0000
  Combined score: 0.0000 -> not a paraphrase (expected paraphrase: False) OK

A: I love drinking coffee in the morning.
B: The stock market crashed after the interest rate hike.
  TF-IDF cosine: 0.0752, token overlap: 0.0714, word order: 0.1429
  Combined score: 0.0876 -> not a paraphrase (expected paraphrase: False) OK

A: She bought a red bicycle yesterday.
B: Yesterday she purchased a red bike.
  TF-IDF cosine: 0.5723, token overlap: 0.5000, word order: 0.5000
  Combined score: 0.5362 -> paraphrase (expected paraphrase: True) OK

Accuracy: 6/6 = 1.000
```

## Tests

```bash
python -m pytest tests/test_paraphrase_detector.py
```

12 tests, all passing.

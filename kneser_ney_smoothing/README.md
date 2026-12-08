# kneser_ney_smoothing

Interpolated Kneser-Ney bigram language model: absolute discounting
(default `D=0.75`) plus a continuation-count backoff distribution, so
unseen bigrams of known words still get sensible probability.

## Usage

```python
from kneser_ney_smoothing.kneser_ney import KneserNeyBigram, CORPUS

model = KneserNeyBigram(CORPUS, discount=0.75)
print(model.probability("cat", "the"))
print(model.perplexity(["the cat sat on the mat"]))
print(model.generate(start="the", max_tokens=8))
```

Sentences may be strings or token sequences. Unseen contexts fall back
to the continuation distribution; out-of-vocabulary words have
probability 0 (perplexity `inf`). Bad discounts, empty training data,
and use before training raise `ValueError`.

## Demo

```bash
python kneser_ney_smoothing/demo.py
```

## Tests

```bash
python -m pytest tests/test_kneser_ney_smoothing.py -q
```

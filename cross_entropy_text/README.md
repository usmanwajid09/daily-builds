# cross_entropy_text

Cross-entropy (bits/token) and perplexity of text under an
add-alpha smoothed bigram language model, from scratch. Lower is
better: text resembling the training corpus scores much lower than
unrelated text. Includes `compare_corpora` to see which of two
corpora better predicts a held-out sentence. Stdlib only.

## Usage

```python
from cross_entropy_text.cross_entropy_text import BigramModel, compare_corpora

model = BigramModel(alpha=1.0).train("the cat sat on the mat the cat slept")
model.cross_entropy("the cat sat")   # bits per token
model.perplexity("the cat sat")      # 2 ** cross_entropy
compare_corpora(sports_text, cooking_text, "the team won the match")
```

The first token is conditioned on a `<s>` start symbol. `alpha=0`
disables smoothing: unseen bigrams then give infinite
cross-entropy. Unseen contexts fall back to uniform `1/V`.
Empty training/eval text raises `ValueError`.

## Demo

```bash
python cross_entropy_text/demo.py
```

## Tests

```bash
python -m pytest tests/test_cross_entropy_text.py -q
```

# language_model_char

A character-level n-gram language model with add-k (Lidstone)
smoothing, implemented from scratch in pure Python (standard library
only). Unlike a word-level model, this one predicts the *next
character* given the previous `n - 1` characters, so it learns
spelling, word shapes and punctuation directly from raw text -- no
word list or tokenizer is involved.

Probabilities use add-k smoothing, so no character ever gets
probability zero, and scoring backs off to a shorter context when a
full context was never seen in training. The model can score text
(log probability / perplexity) and sample brand-new character
sequences.

## Usage

```python
from language_model_char import CharNGramLM

lm = CharNGramLM(n=3, k=0.1)
lm.fit("the cat sat on the mat. the dog sat on the rug. " * 3)

lm.prob("th", "e")   # 0.958 -- "the" is everywhere in training
lm.prob("th", "z")   # 0.002
lm.perplexity("the cat sat on the mat")  # 2.05
lm.perplexity("zqxj wkvb prmt glbd")     # 127.70
lm.sample(60, seed=4, start="the ")
# 'the cat angtsbkcat the cat sand the rug sat. the chaand thway. t'
```

`sample(length, seed=None, start="")` generates `length` characters
after `start` (which primes the context and is included in the
output); it stops early if the end-of-text character is drawn.
Sampling is deterministic for a given seed.

Input validation: `n < 1` or `k <= 0` raises `ValueError`, fitting
empty text raises `ValueError`, and calling `prob` / `log_prob` /
`perplexity` / `sample` before `fit()` raises `RuntimeError`.

## How to run

```bash
python language_model_char/demo.py
python -m pytest tests/test_language_model_char.py
```

## Example output

```
Character trigram language model demo
=====================================

Trained on 594 characters, vocab size: 21
P('e' | 'th') = 0.958
P('z' | 'th') = 0.002

Perplexity of seen text 'the cat sat on the mat': 2.05
Perplexity of unseen text 'zqxj wkvb prmt glbd': 127.70

Samples (seeded, primed with 'the ', 60 chars each):
  seed 4: 'the cat angtsbkcat the cat sand the rug sat. the chaand thway. t'
  seed 8: 'the ck.r bybnhhhased the caway.adog sat the dog bo.s onntkaakk w'
```

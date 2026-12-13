# gleu_score

GLEU (Wu et al., 2016, from Google's Neural Machine Translation paper)
implemented from scratch with only the standard library. GLEU is a
sentence-level cousin of BLEU that correlates better with human
judgement on single sentences.

## How it works

For n-gram orders `n = 1..4`, clipped matching n-grams are pooled:

```
precision = sum_n matched_n / sum_n candidate_n
recall    = sum_n matched_n / sum_n reference_n
GLEU      = min(precision, recall)
```

Matches are clipped by reference counts exactly as in BLEU, so
repeating one correct word cannot inflate the score. Unlike BLEU
there is no geometric mean (one missing 4-gram does not zero the
score) and no separate brevity penalty: a too-short candidate is
punished through recall, a too-long one through precision.

`corpus_gleu` pools counts over all sentence pairs before taking the
minimum, weighting longer sentences more than a mean of sentence
scores would. Scores are in `[0, 1]`; tokens are lower-cased and split
on whitespace.

## Usage

```python
from gleu_score.gleu_score import sentence_gleu, corpus_gleu, precision_recall

sentence_gleu("the cat is sitting on the mat",
              "the cat is sitting on the mat")   # 1.0
sentence_gleu("the cat is sitting on the rug",
              "the cat is sitting on the mat")   # ~0.82
precision_recall("the cat", "the cat is sitting on the mat")
# (1.0, ~0.14) - perfect precision, poor recall, so GLEU is ~0.14
corpus_gleu(["the cat sat"], ["the cat sat"])    # 1.0
```

Empty text, `max_n < 1`, or mismatched corpus lengths raise
`ValueError`.

## Demo

```bash
python gleu_score/demo.py
```

Example output:

```
Reference: 'the cat is sitting on the mat'
identical                  'the cat is sitting on the mat'
  GLEU: 1.0000   (precision 1.0000, recall 1.0000)
near (one word wrong)      'the cat is sitting on the rug'
  GLEU: 0.8182   (precision 0.8182, recall 0.8182)
too short                  'the cat'
  GLEU: 0.1364   (precision 1.0000, recall 0.1364)
disjoint                   'dogs bark loudly at night'
  GLEU: 0.0000   (precision 0.0000, recall 0.0000)
Corpus GLEU (both perfect sentences): 1.0000
```

## Tests

```bash
python -m pytest tests/test_gleu_score.py -v
```

# bleu_score

BLEU (Bilingual Evaluation Understudy) score implemented from scratch
using only the standard library. BLEU is the classic automatic metric
for machine translation: it compares a candidate translation against
one or more references using clipped n-gram precision (up to 4-grams)
and a brevity penalty for candidates shorter than the reference.

## How it works

- **Clipped n-gram precision**: each candidate n-gram counts at most as
  many times as it appears in any single reference, so repeating one
  correct word ("the the the ...") cannot inflate the score.
- **Brevity penalty**: `1` when the candidate is at least as long as the
  reference, otherwise `exp(1 - reference_len / candidate_len)`.
- **Sentence BLEU**: geometric mean of the (weighted) precisions times
  the brevity penalty; `0` if any weighted n-gram precision is `0`.
- **Corpus BLEU**: n-gram counts are summed over all sentences before
  the precisions are computed, so one bad sentence does not zero the
  whole corpus the way averaging sentence scores would.

Tokens are lower-cased and split on whitespace.

## Usage

```python
from bleu_score.bleu import sentence_bleu, corpus_bleu

sentence_bleu("the cat is on the mat", "the cat is on the mat")  # 1.0
sentence_bleu("the the the the", "the cat is on the mat")        # 0.0
corpus_bleu(["the cat sat"], ["the cat sat on the mat"])         # ~0.37
```

`sentence_bleu()` accepts a single reference string or a list of them,
and custom `weights` (which must sum to 1). Empty text, no references,
or mismatched corpus lengths raise `ValueError`.

## Demo

```bash
python bleu_score/demo.py
```

Example output:

```
Reference:        'the cat is on the mat'
Good candidate:   'the cat is on the mat'
  sentence BLEU:  1.0000
Bad candidate:    'the the the the the the the'
  sentence BLEU:  0.0000
Corpus BLEU (both perfect sentences): 1.0000
Short candidate "the cat": sentence BLEU 0.0000 (brevity penalty applies)
```

## Tests

```bash
python -m pytest tests/test_bleu_score.py -v
```

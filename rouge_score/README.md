# rouge_score

ROUGE-1, ROUGE-2 and ROUGE-L (F1) implemented from scratch using only
the standard library. ROUGE is the standard automatic metric for
summarisation: it measures how much of a reference summary a candidate
summary recovers.

## How it works

- **ROUGE-N**: count the n-grams shared between candidate and
  reference (with multiplicity clipped to the reference count).
  Precision = overlap / candidate n-grams, recall = overlap /
  reference n-grams, F1 = their harmonic mean.
- **ROUGE-L**: same precision/recall/F1 idea, but the overlap is the
  length of the longest common subsequence of the two token lists, so
  word order matters without requiring exact consecutive matches.
- Tokens are lower-cased and split on whitespace.

## Usage

```python
from rouge_score.rouge import rouge_n, rouge_l, rouge_scores

rouge_n("the cat sat", "the cat sat on the mat", n=1)
# {'precision': 1.0, 'recall': 0.5, 'f1': 0.6666...}
rouge_l("the cat sat", "the cat sat on the mat")
rouge_scores("the cat sat", "the cat sat on the mat")
# {'rouge-1': {...}, 'rouge-2': {...}, 'rouge-l': {...}}
```

Empty text raises `ValueError`; a non-string raises `TypeError`.

## Demo

```bash
python rouge_score/demo.py
```

Example output:

```
Reference: 'the cat sat on the mat and slept all afternoon'
Good summary: 'the cat sat on the mat'
  rouge-1  P=1.0000 R=0.6000 F1=0.7500
  rouge-2  P=1.0000 R=0.5556 F1=0.7143
  rouge-l  P=1.0000 R=0.6000 F1=0.7500
Bad summary : 'dogs bark loudly at night'
  rouge-1  P=0.0000 R=0.0000 F1=0.0000
  rouge-2  P=0.0000 R=0.0000 F1=0.0000
  rouge-l  P=0.0000 R=0.0000 F1=0.0000
```

## Tests

```bash
python -m pytest tests/test_rouge_score.py -v
```

# chrf_score

chrF (Popović, 2015) and chrF++ (Popović, 2017) implemented from
scratch with only the standard library. chrF scores a candidate
translation against a reference using **character** n-grams instead of
word n-grams, so a candidate that gets word forms almost right
("sits" for "sitting") still earns partial credit — useful for
morphologically rich languages.

## How it works

- For each character n-gram order `n = 1..6`, clipped precision `chrP_n`
  and recall `chrR_n` are computed (a candidate n-gram matches at most
  as many times as it occurs in the reference).
- Precision and recall are averaged over the orders that occur, then
  combined as an F-beta score with `beta=2` (recall weighted 4x
  precision): `(1+beta^2)·P·R / (beta^2·P + R)`.
- Whitespace is removed before extracting character n-grams (as in
  sacreBLEU); matching is case-sensitive.
- `word_order=2` adds word unigrams/bigrams to the same average,
  giving chrF++.
- `corpus_chrf` sums n-gram counts over all sentence pairs before
  averaging, rather than averaging sentence scores.

Scores are in `[0, 1]`: 1.0 is a perfect match, 0.0 no shared n-grams.

## Usage

```python
from chrf_score.chrf_score import sentence_chrf, corpus_chrf

sentence_chrf("the cat is sitting on the mat",
              "the cat is sitting on the mat")          # 1.0
sentence_chrf("the cat is sits on the mat",
              "the cat is sitting on the mat")          # ~0.69
sentence_chrf("the cat is sits on the mat",
              "the cat is sitting on the mat", word_order=2)  # chrF++ ~0.71
corpus_chrf(["the cat sat"], ["the cat sat"])           # 1.0
```

Empty text, `char_order < 1`, `word_order < 0`, `beta <= 0`, or
mismatched corpus lengths raise `ValueError`.

## Demo

```bash
python chrf_score/demo.py
```

Example output:

```
Reference: 'the cat is sitting on the mat'
identical                    'the cat is sitting on the mat'
  chrF: 1.0000   chrF++ (word_order=2): 1.0000
near (one word form off)     'the cat is sits on the mat'
  chrF: 0.6939   chrF++ (word_order=2): 0.7114
near (one word wrong)        'the cat is sitting on the rug'
  chrF: 0.8526   chrF++ (word_order=2): 0.8508
disjoint                     'zzzzz qqqqq xxxxx'
  chrF: 0.0000   chrF++ (word_order=2): 0.0000
Corpus chrF (both perfect sentences): 1.0000
```

## Tests

```bash
python -m pytest tests/test_chrf_score.py -v
```

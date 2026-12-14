# ribes_score

RIBES — Rank-based Intuitive Bilingual Evaluation Score (Isozaki et
al., 2010) — implemented from scratch with only the standard library.
RIBES was designed for language pairs with very different word order,
where n-gram metrics punish correct translations whose phrases are
legitimately reordered. Instead it asks: of the words the candidate
shares with the reference, are they in the same relative order?

## How it works

- Candidate words are aligned to reference positions (each takes the
  earliest still-unused matching position), giving reference ranks in
  candidate order.
- Kendall's tau rank correlation of that sequence measures order
  agreement: `tau = (concordant - discordant) / all pairs`, normalised
  to `(tau + 1) / 2` in `[0, 1]` (1 = same order, 0 = reversed).
- The score multiplies that by unigram precision (matched / candidate
  words, so unmatched words still hurt) and a BLEU-style brevity
  penalty `exp(1 - reference_len / candidate_len)` for short
  candidates:

```
RIBES = BP * precision * (tau + 1) / 2
```

- With fewer than two matched words there is no order to correlate:
  one match gives a tau factor of 1 (precision/BP still apply), zero
  matches score 0.
- `corpus_ribes` is the macro-average of sentence scores, since rank
  correlation is inherently sentence-level.

Scores are in `[0, 1]`; tokens are lower-cased, split on whitespace.

## Usage

```python
from ribes_score.ribes_score import sentence_ribes, corpus_ribes, kendall_tau

sentence_ribes("the cat sat on a mat", "the cat sat on a mat")  # 1.0
sentence_ribes("on a mat the cat sat", "the cat sat on a mat")  # 0.4
sentence_ribes("mat a on sat cat the", "the cat sat on a mat")  # 0.0 (reversed)
kendall_tau([0, 1, 2, 3])   # 1.0
kendall_tau([3, 2, 1, 0])   # -1.0
corpus_ribes(["the cat sat"], ["the cat sat"])                  # 1.0
```

Empty text or mismatched corpus lengths raise `ValueError`.

## Demo

```bash
python ribes_score/demo.py
```

Example output:

```
Reference: 'the cat sat on a mat'
identical                  'the cat sat on a mat'
  RIBES: 1.0000
near (one word wrong)      'the cat sat on a rug'
  RIBES: 0.8333
phrases swapped            'on a mat the cat sat'
  RIBES: 0.4000
fully reversed             'mat a on sat cat the'
  RIBES: 0.0000
disjoint                   'dogs bark loudly at night'
  RIBES: 0.0000
Corpus RIBES (both perfect sentences): 1.0000
```

## Tests

```bash
python -m pytest tests/test_ribes_score.py -v
```

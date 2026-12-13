# nist_score

NIST (Doddington, 2002) implemented from scratch with only the
standard library. NIST is BLEU's information-weighted cousin: matching
a rare, content-bearing phrase counts for more than matching "of the".

## How it works

Each n-gram is weighted by how surprising its last word is given the
words before it:

```
Info(w1..wn) = log2( count(w1..w_{n-1}) / count(w1..wn) )
Info(w1)     = log2( total_words / count(w1) )
```

For each order `n = 1..5`, the information of the clipped matching
candidate n-grams is divided by the information of all candidate
n-grams of that order; the ratios are **summed** (not averaged) and a
brevity penalty is applied:

```
NIST = BP * sum_n matched_info_n / candidate_info_n
BP   = exp(beta * ln^2(min(candidate_len / reference_len, 1)))
```

with `beta` chosen so BP = 0.5 when the candidate is two thirds of the
reference length. Because the ratios are summed, a **perfect match
scores 5.0** (the default `max_n`), not 1.0; 0.0 means nothing matched.

Information weights normally come from a large reference corpus; here
they are estimated from the supplied reference(s) as the negative log
of an add-alpha smoothed conditional probability (`alpha = 0.1`), so
weights stay finite and positive even for a single reference sentence
and unseen candidate n-grams get a large weight in the denominator.
`corpus_nist` pools the information ratios over all pairs and estimates
weights from every reference. Tokens are lower-cased, split on
whitespace.

## Usage

```python
from nist_score.nist_score import sentence_nist, corpus_nist

sentence_nist("the cat is sitting on the warm mat",
              "the cat is sitting on the warm mat")   # 5.0
sentence_nist("the cat is sitting on the warm rug",
              "the cat is sitting on the warm mat")   # ~2.52
sentence_nist("dogs bark loudly", "the cat sat")      # 0.0
corpus_nist(["the cat sat on a mat"], ["the cat sat on a mat"])  # 5.0
```

Empty text, `max_n < 1`, or mismatched corpus lengths raise
`ValueError`.

## Demo

```bash
python nist_score/demo.py
```

Example output:

```
Reference: 'the cat is sitting on the warm mat'
identical                  'the cat is sitting on the warm mat'
  NIST: 5.0000 (perfect match scores 5.0)
near (one word wrong)      'the cat is sitting on the warm rug'
  NIST: 2.5217 (perfect match scores 5.0)
too short                  'the cat'
  NIST: 0.0006 (perfect match scores 5.0)
disjoint                   'dogs bark loudly at night outside'
  NIST: 0.0000 (perfect match scores 5.0)
Corpus NIST (both perfect sentences): 5.0000
```

## Tests

```bash
python -m pytest tests/test_nist_score.py -v
```

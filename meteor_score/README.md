# meteor_score

METEOR metric with exact-match unigram alignment (no stemming or
synonyms): precision/recall over matched unigrams, recall-weighted
Fmean (`alpha=0.9`), and a fragmentation penalty
`gamma * (chunks/matches) ** beta` (`gamma=0.5`, `beta=3`) that
punishes scrambled word order. Strings or token sequences; stdlib only.

## Usage

```python
from meteor_score.meteor import meteor, meteor_details, corpus_meteor

meteor("the cat sat on the mat", "the cat sat on mat")
meteor_details("a b c", "a b c")   # score, P, R, chunks, ...
corpus_meteor(["a b", "c d"], ["a b", "c x"])  # mean sentence score
```

An empty reference raises `ValueError`; an empty hypothesis scores
0.0. `alpha`/`gamma` must be in [0, 1] and `beta` positive.

## Demo

```bash
python meteor_score/demo.py
```

## Tests

```bash
python -m pytest tests/test_meteor_score.py -q
```

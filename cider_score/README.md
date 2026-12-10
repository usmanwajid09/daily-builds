# cider_score

CIDEr caption metric: TF-IDF vectors over word n-grams (n=1..4),
cosine similarity against each reference caption, averaged over
references and over the n-gram orders the candidate has. Document
frequencies come from the reference corpus (smoothed IDF
`log((N+1)/(df+1)) + 1`); the score is in [0, 1] rather than
original CIDEr's x10 scale. Text is lower-cased; stdlib only.

## Usage

```python
from cider_score.cider import cider, corpus_cider

refs = ["a cat sits on a mat", "a cat is sitting on the mat"]
cider("a cat on a mat", refs)
corpus_cider(["a cat on a mat"], [refs])   # corpus-wide IDF, mean score
```

Empty candidate, empty reference list, or an empty reference raise
`ValueError`; `n_max` must be a positive integer.

## Demo

```bash
python cider_score/demo.py
```

## Tests

```bash
python -m pytest tests/test_cider_score.py -q
```

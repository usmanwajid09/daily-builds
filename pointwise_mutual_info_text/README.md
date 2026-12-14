# pointwise_mutual_info_text

Finds collocations — word pairs that occur together far more often than
chance — using pointwise mutual information (PMI).

## How it works

For adjacent bigrams, with counts over the token total `N`:

```
PMI(x, y)  = log2( P(x, y) / (P(x) * P(y)) )
NPMI(x, y) = PMI(x, y) / -log2(P(x, y))        # in [-1, 1]
```

PMI favours rare-but-exclusive pairs, so `find_collocations` takes a
`min_count` filter and can rank by `pmi`, `npmi`, or raw `count`.
`exclude_stopwords=True` drops bigrams containing a stopword (counts still
come from the full text). NPMI = 1 means the two words only ever occur
together; 0 means independence.

## Usage

```python
from pointwise_mutual_info_text.pointwise_mutual_info_text import (
    find_collocations, pmi, normalized_pmi)

pmi(count_xy=2, count_x=2, count_y=2, total=4)   # 1.0
find_collocations("machine learning and deep learning", min_count=1)
# [{'bigram': ('deep', 'learning'), 'count': 1, 'pmi': ..., 'npmi': ...}, ...]
```

Input may be a string or a pre-tokenized list of tokens.

## Run

```bash
python pointwise_mutual_info_text/demo.py
python -m pytest tests/test_pointwise_mutual_info_text.py -q
```

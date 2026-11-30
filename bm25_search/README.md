# bm25_search

BM25 (Okapi) ranking over a small built-in corpus of 8 documents.
Builds an index with term frequencies, document lengths and inverse
document frequencies, then ranks documents for a query with the
classic BM25 formula (defaults `k1=1.5`, `b=0.75`).

## Usage

```python
from bm25_search.model import BM25Index, CORPUS

index = BM25Index(CORPUS)
print(index.search("python programming language", top_n=3))
# [('python-intro', 5.2961...), ('python-data', 1.8253...)]
```

`search()` raises `ValueError` for an empty query or `top_n < 1`;
the constructor raises `ValueError` for an empty corpus or an
out-of-range `b`.

## Demo

```bash
python bm25_search/demo.py
```

Example output:

```
corpus: 8 documents, avg length 15.9 tokens
query:  "python programming language"
  1. python-intro   score 5.2961
  2. python-data    score 1.8253
query:  "cats sleep"
  1. cats           score 3.3799
```

## Tests

```bash
python -m pytest tests/test_bm25_search.py -q
```

11 tests: tokenisation, ranking order, empty-result queries,
`top_n` handling, and input validation.

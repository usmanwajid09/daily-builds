# tfidf_cosine_search

TF-IDF index with cosine-similarity ranking. TF is `count / doc length`,
IDF is smoothed `log((1 + N) / (1 + df)) + 1`. Documents can be added
after construction; vocabulary/IDF always reflect the current index.

## Usage

```python
from tfidf_cosine_search.tfidf_search import TfidfIndex, CORPUS

index = TfidfIndex(CORPUS)
index.add_document("ml", "Machine learning models learn from data")
print(index.search("python programming", top_k=3))
print(index.vocabulary, index.idf("python"))
```

Duplicate/empty doc ids, empty documents or queries, `top_k < 1`, and
searching an empty index raise `ValueError`; out-of-vocabulary queries
return `[]`.

## Demo

```bash
python tfidf_cosine_search/demo.py
```

## Tests

```bash
python -m pytest tests/test_tfidf_cosine_search.py -q
```

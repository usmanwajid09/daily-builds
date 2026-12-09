# jaccard_similarity_search

Jaccard-similarity search over documents represented as sets of word
shingles (n-grams; `shingle_size=1` is plain tokens, 2 is bigrams).
Top-k results with an optional similarity threshold. Stdlib only.

## Usage

```python
from jaccard_similarity_search.jaccard_search import JaccardIndex, CORPUS, jaccard

index = JaccardIndex(CORPUS)
index.search("python programming and data analysis", top_k=3)
index.search("python", threshold=0.2)
index.similar_to("cats", top_k=2)
jaccard({1, 2, 3}, {2, 3, 4})  # 0.5
```

Empty corpus/query, duplicate doc ids, `top_k < 1`, and thresholds
outside [0, 1] raise `ValueError`. Texts shorter than the shingle
size form a single whole-text shingle.

## Demo

```bash
python jaccard_similarity_search/demo.py
```

## Tests

```bash
python -m pytest tests/test_jaccard_similarity_search.py -q
```

# fuzzy_string_search

Fuzzy search over a list of strings. Score combines normalised
Levenshtein edit similarity (weight 0.6) with padded character-trigram
Jaccard similarity (weight 0.4); identical strings score 1.0.

## Usage

```python
from fuzzy_string_search.fuzzy_search import FuzzySearcher, levenshtein, similarity

print(levenshtein("kitten", "sitting"))          # 3
print(similarity("Lahor", "Lahore"))             # 0.75
print(FuzzySearcher(["Lahore", "Karachi"]).search("Lahor", threshold=0.5))
```

Empty queries/items, non-string items, thresholds outside `[0, 1]`, and
`top_k < 1` raise `TypeError`/`ValueError`. Matching is case-insensitive
unless `case_sensitive=True`.

## Demo

```bash
python fuzzy_string_search/demo.py
```

## Tests

```bash
python -m pytest tests/test_fuzzy_string_search.py -q
```

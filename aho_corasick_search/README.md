# aho_corasick_search

Aho-Corasick multi-pattern search: a trie plus failure links scans
the text once in O(len(text) + matches), reporting overlapping
matches too. Case-sensitive; duplicate patterns are de-duplicated
(first occurrence kept); match end indices are exclusive. Stdlib only.

## Usage

```python
from aho_corasick_search.aho_corasick import AhoCorasick

searcher = AhoCorasick(["he", "she", "hers"])
searcher.find_all("ushers")   # [('she', 1, 4), ('he', 2, 4), ('hers', 2, 6)]
searcher.count("ushers")      # {'he': 1, 'she': 1, 'hers': 1}
```

Matches are ordered by end position, longest pattern first at the
same end. Empty pattern list or an empty pattern raises `ValueError`;
a single string instead of a pattern list raises `TypeError`.

## Demo

```bash
python aho_corasick_search/demo.py
```

## Tests

```bash
python -m pytest tests/test_aho_corasick_search.py -q
```

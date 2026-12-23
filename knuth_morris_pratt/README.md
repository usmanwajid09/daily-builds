# knuth_morris_pratt

Knuth–Morris–Pratt string search: finds every occurrence of a pattern in a
text in O(n + m) time via the LPS table, including overlapping matches.
Matching is case-sensitive.

## Usage

```python
from knuth_morris_pratt.knuth_morris_pratt import build_lps, find_all, find_first, count_occurrences

build_lps("ABABCABAB")        # [0, 0, 1, 2, 0, 1, 2, 3, 4]
find_all("aaaa", "aa")        # [0, 1, 2]  (overlaps included)
find_first("hello", "ll")     # 2
count_occurrences("aaaa", "aa")  # 3
```

An empty pattern raises `ValueError`; non-string input raises `TypeError`.
A pattern longer than the text simply returns no matches.

Run the demo: `python knuth_morris_pratt/demo.py`

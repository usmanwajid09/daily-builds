# suffix_array

Suffix array construction, pattern search, and LCP array. Standard
library only.

## How it works

The **suffix array** lists the starting positions of a text's suffixes
in lexicographic order (`banana` → `[5, 3, 1, 0, 4, 2]`). It is built
with the doubling algorithm: suffixes are repeatedly re-sorted by
their first `k`, then `2k`, characters using rank pairs. The **LCP
array** (Kasai's algorithm) gives, for each suffix in that order, how
many leading characters it shares with the previous suffix.
`search` binary-searches the array for the range of suffixes starting
with the pattern, so overlapping matches are found. The maximum LCP
value yields the longest repeated substring.

## Usage

```python
from suffix_array.suffix_array import build_suffix_array, lcp_array, search

build_suffix_array("banana")  # [5, 3, 1, 0, 4, 2]
lcp_array("banana")           # [0, 1, 3, 0, 0, 2]
search("banana", "ana")       # [1, 3]
```

Empty/non-string texts and patterns, and suffix arrays that are not a
permutation of `range(len(text))`, raise `ValueError`.

## Demo

```bash
python suffix_array/demo.py
```

## Limitations

Pure-Python sorting makes this fine for teaching and moderate texts,
not genome-scale input; no sentinel is appended, so suffixes are the
plain suffixes of the text.

## Tests

```bash
python -m pytest tests/test_suffix_array.py -q
```

# edit_distance

Edit-distance utilities: Levenshtein distance, true
Damerau-Levenshtein distance, normalized similarity, and fuzzy
best-match search over a word list. Standard library only.

## What it does

- `levenshtein(a, b)` — minimum insertions, deletions and
  substitutions (classic DP, two rows).
- `damerau_levenshtein(a, b)` — true Damerau-Levenshtein
  (Lowrance–Wagner): adjacent transpositions cost 1, with no
  restriction on editing the same substring twice. So `"ca"` →
  `"abc"` costs 2 (transpose + insert) where Levenshtein costs 3,
  and `"ab"` → `"ba"` costs 1 instead of 2.
- `normalized_similarity(a, b, metric=...)` — similarity in [0, 1]:
  `1 - distance / max(len)`. Identical strings score 1.0.
- `best_match(query, candidates, metric=..., limit=5)` — ranks
  candidates by closeness, returning `(word, distance, similarity)`
  tuples, best first, ties broken alphabetically.
- `distance_matrix(words, metric=...)` — pairwise distance matrix.

Empty strings are valid inputs (distance is the other string's
length). Bad input raises clear errors: `TypeError` for non-strings,
`ValueError` for an empty candidate list, a bad `limit`, or an
unknown metric.

## How to run

```bash
python edit_distance/demo.py
python -m pytest tests/test_edit_distance.py -q
```

## Example output

```
Levenshtein:
  kitten -> sitting : 3
  flaw   -> lawn    : 2
  ''     -> abc     : 3

Transposition: 'ca' -> 'abc'
  Levenshtein : 3
  Damerau     : 2

Normalized similarity (Levenshtein):
  kitten / sitting : 0.571
  apple  / apple   : 1.000
  apple  / orange  : 0.167

Fuzzy best match for 'aple' over ['apple', 'apply', 'apples', 'banana', 'grape', 'pineapple']:
  apple     distance=1 similarity=0.800
  apples    distance=2 similarity=0.667
  apply     distance=2 similarity=0.600

Pairwise distance matrix for ['cat', 'cut', 'dog']:
  [0, 1, 3]
  [1, 0, 3]
  [3, 3, 0]
```

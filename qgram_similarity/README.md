# qgram_similarity

q-gram profile similarity/distance from scratch. A profile is the
multiset of length-q substrings; with padding (default) `q-1` pad
characters wrap both ends so edge characters count fully.
Distance is the L1 profile difference; similarity normalises it to
[0, 1] (1.0 = identical profiles). Configurable `q`, `pad`,
`pad_char`, `lowercase`. Stdlib only.

## Usage

```python
from qgram_similarity.qgram_similarity import (
    qgram_profile, qgram_similarity, qgram_distance, most_similar)

qgram_profile("abc", q=2)        # Counter({'#a':1, 'ab':1, 'bc':1, 'c#':1})
qgram_similarity("abc", "abd")   # 0.5
qgram_distance("abc", "abd")     # 4
most_similar("libary", ["library", "liberty"])
```

Unlike set-based Dice, repeated q-grams count with multiplicity.
Invalid `q` (< 1 or non-int) and multi-character `pad_char` raise
`ValueError`/`TypeError`.

## Demo

```bash
python qgram_similarity/demo.py
```

## Tests

```bash
python -m pytest tests/test_qgram_similarity.py -q
```

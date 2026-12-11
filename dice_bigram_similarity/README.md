# dice_bigram_similarity

Sorensen-Dice similarity over character-bigram sets, from scratch:
`2|A∩B| / (|A|+|B|)`. 1.0 means identical bigram sets, 0.0 means no
shared bigram. Cheap fuzzy matching for names and typos. Stdlib only.

## Usage

```python
from dice_bigram_similarity.dice_bigram_similarity import (
    dice_similarity, most_similar)

dice_similarity("night", "nacht")          # 0.25
most_similar("michal", ["michael", "rachel"])  # [('michael', 0.727), ...]
```

Case-insensitive by default (`lowercase=False` to change). Equal
strings score 1.0 even when shorter than two characters; a short
string against a different one scores 0.0. Non-string input raises
`TypeError`; an empty candidate list raises `ValueError`.

## Demo

```bash
python dice_bigram_similarity/demo.py
```

## Tests

```bash
python -m pytest tests/test_dice_bigram_similarity.py -q
```

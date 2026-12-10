# wer_calculator

Word Error Rate via word-level Levenshtein alignment with backtrace:
substitutions, deletions and insertions are counted separately and
the full alignment is available. Ties break towards
match/substitution, then deletion, then insertion. Strings or token
sequences; stdlib only.

## Usage

```python
from wer_calculator.wer import wer, alignment, error_counts

wer("the cat sat", "the dog sat")        # 1/3
error_counts("a b c", "a x c d")         # 1 sub, 0 del, 1 ins
alignment("a b", "a")                    # match + deletion
```

An empty reference raises `ValueError`; an empty hypothesis scores
1.0. WER can exceed 1.0 with many insertions.

## Demo

```bash
python wer_calculator/demo.py
```

## Tests

```bash
python -m pytest tests/test_wer_calculator.py -q
```

# longest_increasing_subsequence

**Longest increasing subsequence** in O(n log n) via patience
sorting: `tails[k]` holds the smallest possible last value of an
increasing subsequence of length `k+1`, updated by binary search.
Predecessor links reconstruct one actual optimal subsequence, not
just its length. Standard library only.

## Usage

```python
from longest_increasing_subsequence.longest_increasing_subsequence import (
    lis_length, lis_sequence)

lis_sequence([10, 9, 2, 5, 3, 7, 101, 18])  # [2, 3, 7, 18]
lis_length([10, 9, 2, 5, 3, 7, 101, 18])    # 4
lis_sequence([1, 2, 2, 3])                  # [1, 2, 3]  (strict)
lis_sequence([1, 2, 2, 3], strict=False)    # [1, 2, 2, 3]  (non-decreasing)
```

Empty input gives `[]` / `0`. Strings, non-numbers, booleans and
non-finite values (NaN/inf) raise `ValueError`.

## Demo

```bash
python longest_increasing_subsequence/demo.py
```

## Tests

```bash
python -m pytest tests/test_longest_increasing_subsequence.py -q
```

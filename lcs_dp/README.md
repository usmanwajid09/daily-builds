# lcs_dp

**Longest common subsequence** by dynamic programming — the longest
sequence appearing in both inputs in the same order (not necessarily
contiguously). The core of diff tools and DNA sequence comparison.
Fills the classic `(m+1) x (n+1)` table, then backtracks to
reconstruct one optimal subsequence. Standard library only.

## Usage

```python
from lcs_dp.lcs_dp import lcs_length, lcs_sequence, lcs_table

lcs_sequence("ABCBDAB", "BDCABA")        # 'BCBA' (one optimum)
lcs_length("ABCBDAB", "BDCABA")          # 4
lcs_sequence([1, 2, 3, 4], [2, 4, 1])    # [2, 4]
lcs_table("AB", "BA")                    # full DP table
```

Strings in → string out; lists/tuples in → list out. `None`, bytes
and non-sequence inputs raise `ValueError`.

## Demo

```bash
python lcs_dp/demo.py
```

## Tests

```bash
python -m pytest tests/test_lcs_dp.py -q
```

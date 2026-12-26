# coin_change_dp

**Coin change** by dynamic programming (unlimited coins per
denomination): fewest coins to make an amount, and how many distinct
combinations make it. DP matters because greedy is not always
optimal — with coins `[1, 3, 4]` making 6, greedy gives 4+1+1 but
3+3 needs only 2 coins. Standard library only.

## Usage

```python
from coin_change_dp.coin_change_dp import min_coin_change, count_ways

min_coin_change([1, 3, 4], 6)     # (2, [3, 3])
min_coin_change([1, 5, 10, 25], 63)  # (6, [25, 25, 10, 1, 1, 1])
min_coin_change([2, 4], 7)        # (None, [])  -- impossible
min_coin_change([1, 5], 0)        # (0, [])
count_ways([2, 5, 3, 6], 10)      # 5 combinations (order ignored)
```

Duplicate denominations are deduplicated. Empty/non-positive/
non-integer coins and negative or non-integer amounts raise
`ValueError`.

## Demo

```bash
python coin_change_dp/demo.py
```

## Tests

```bash
python -m pytest tests/test_coin_change_dp.py -q
```

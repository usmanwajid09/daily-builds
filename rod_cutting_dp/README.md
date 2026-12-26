# rod_cutting_dp

Rod cutting (CLRS) by bottom-up dynamic programming: given the price of
each piece length, cut a rod of length `n` to maximise revenue, in
O(n^2) time and O(n) space, with reconstruction of the optimal cuts.

## API
- `max_revenue(prices, n=None) -> (revenue, cuts)`
- `optimal_cuts(prices, n=None) -> list[int]`
- `revenue_table(prices, n=None) -> list` (best revenue for 0..n)
- `greedy_cut(prices, n=None) -> (revenue, cuts)` (density greedy, for contrast)

`prices[i]` is the price of length `i+1`; `n` defaults to `len(prices)`
and may exceed it (pieces are unlimited). Invalid input raises `ValueError`.

## Run
```bash
python -m rod_cutting_dp.demo
python -m pytest tests/test_rod_cutting_dp.py -q
```

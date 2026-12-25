# knapsack_dp

Three knapsack variants from scratch:

- `knapsack_01(weights, values, capacity)` — DP table + item reconstruction
- `unbounded_knapsack(...)` — unlimited copies, returns per-item counts
- `fractional_knapsack(...)` — greedy by value density (upper bound on 0/1)

Run `python demo.py`; tests in `tests/test_knapsack_dp.py`.

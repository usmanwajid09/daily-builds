# subset_sum_dp

Subset sum by pseudo-polynomial DP in O(n * total): find a subset
summing to a target (with reconstruction), count subsets, list
reachable sums, and split into two equal-sum halves.

## API
- `subset_sum(numbers, target) -> list[int] | None` (`[]` for target 0)
- `count_subsets(numbers, target) -> int`
- `reachable_sums(numbers) -> list[int]`
- `can_partition(numbers) -> bool`
- `partition(numbers) -> (list, list) | None`

Numbers must be non-negative integers; invalid input raises `ValueError`.

## Run
```bash
python -m subset_sum_dp.demo
python -m pytest tests/test_subset_sum_dp.py -q
```

import pytest
from subset_sum_dp import subset_sum, count_subsets, reachable_sums, can_partition, partition

NUMS = [3, 34, 4, 12, 5, 2]

def test_found_subset_sums_to_target():
    sub = subset_sum(NUMS, 9)
    assert sub is not None and sum(sub) == 9

def test_impossible_target():
    assert subset_sum(NUMS, 61) is None  # above total 60
    assert subset_sum([2, 4], 3) is None

def test_whole_set():
    sub = subset_sum(NUMS, sum(NUMS))
    assert sorted(sub) == sorted(NUMS)

def test_target_zero():
    assert subset_sum(NUMS, 0) == []
    assert count_subsets(NUMS, 0) == 1

def test_empty_numbers():
    assert subset_sum([], 0) == []
    assert subset_sum([], 5) is None
    assert reachable_sums([]) == [0]

def test_count_subsets():
    assert count_subsets([1, 2, 3], 3) == 2  # {3}, {1,2}
    assert count_subsets([1, 1, 1], 2) == 3

def test_count_impossible():
    assert count_subsets([2, 4], 3) == 0

def test_reachable_sums():
    assert reachable_sums([1, 2]) == [0, 1, 2, 3]
    assert reachable_sums([2, 4]) == [0, 2, 4, 6]

def test_can_partition_true():
    assert can_partition([1, 5, 11, 5]) is True

def test_can_partition_false():
    assert can_partition([1, 2, 3, 5]) is False
    assert can_partition([1, 2, 4]) is False  # odd total

def test_partition_sums_equal():
    a, b = partition([1, 5, 11, 5])
    assert sum(a) == sum(b) == 11
    assert sorted(a + b) == [1, 5, 5, 11]

def test_partition_none():
    assert partition([1, 2, 3, 5]) is None

def test_duplicates_used_once_each():
    sub = subset_sum([5, 5], 10)
    assert sorted(sub) == [5, 5]
    assert subset_sum([5], 10) is None

def test_negative_number_rejected():
    with pytest.raises(ValueError):
        subset_sum([1, -2], 1)

def test_non_integer_rejected():
    with pytest.raises(ValueError):
        subset_sum([1.5, 2], 3)
    with pytest.raises(ValueError):
        subset_sum([1, 2], -1)

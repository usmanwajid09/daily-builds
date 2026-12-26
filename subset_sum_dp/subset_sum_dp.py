"""Subset sum by dynamic programming.

Given non-negative integers, decide whether some subset sums to a
target, reconstruct one such subset, count subsets, list reachable
sums, and split the set into two equal-sum halves. Classic
pseudo-polynomial DP: O(n * total) time.
"""

def _validate(numbers, target=None):
    if not isinstance(numbers, (list, tuple)):
        raise ValueError("numbers must be a list of non-negative integers")
    for x in numbers:
        if isinstance(x, bool) or not isinstance(x, int):
            raise ValueError("every number must be an integer")
        if x < 0:
            raise ValueError("numbers must be non-negative")
    if target is not None:
        if isinstance(target, bool) or not isinstance(target, int):
            raise ValueError("target must be an integer")
        if target < 0:
            raise ValueError("target must be non-negative")
    return list(numbers)

def reachable_sums(numbers):
    """Sorted list of every sum some subset can make (includes 0)."""
    numbers = _validate(numbers)
    reachable = {0}
    for x in numbers:
        reachable |= {s + x for s in reachable}
    return sorted(reachable)

def subset_sum(numbers, target):
    """One subset (list of values) summing to target, or None.

    The empty subset sums to 0, so target 0 returns [].
    """
    numbers = _validate(numbers, target)
    # parent[sum] = (previous_sum, index used) for reconstruction
    parent = {0: None}
    for idx, x in enumerate(numbers):
        for s in list(parent.keys()):
            ns = s + x
            if ns <= target and ns not in parent:
                parent[ns] = (s, idx)
        if target in parent:
            break
    if target not in parent:
        return None
    out, s = [], target
    while parent[s] is not None:
        prev, idx = parent[s]
        out.append(numbers[idx])
        s = prev
    return list(reversed(out))

def count_subsets(numbers, target):
    """Number of subsets (by index) summing to target."""
    numbers = _validate(numbers, target)
    counts = [0] * (target + 1)
    counts[0] = 1
    for x in numbers:
        for s in range(target, x - 1, -1):
            counts[s] += counts[s - x]
    return counts[target]

def can_partition(numbers):
    """True if the numbers split into two subsets of equal sum."""
    numbers = _validate(numbers)
    total = sum(numbers)
    if total % 2:
        return False
    return subset_sum(numbers, total // 2) is not None

def partition(numbers):
    """(subset_a, subset_b) with equal sums, or None if impossible."""
    numbers = _validate(numbers)
    total = sum(numbers)
    if total % 2:
        return None
    a = subset_sum(numbers, total // 2)
    if a is None:
        return None
    # remove one occurrence of each chosen value to form the rest
    rest = list(numbers)
    for v in a:
        rest.remove(v)
    return a, rest

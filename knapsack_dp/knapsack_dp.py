"""Knapsack solvers: 0/1 (DP + reconstruction), unbounded (DP),
and fractional (greedy by value density, the LP relaxation bound).
"""


def _validate(weights, values, capacity):
    weights, values = list(weights), list(values)
    if len(weights) != len(values):
        raise ValueError("weights and values must have the same length")
    if capacity < 0:
        raise ValueError("capacity must be non-negative")
    for w in weights:
        if w < 0:
            raise ValueError("weights must be non-negative")
    for v in values:
        if v < 0:
            raise ValueError("values must be non-negative")
    return weights, values


def knapsack_01(weights, values, capacity):
    """Best value taking each item at most once.

    Integer weights/capacity. Returns (best_value, chosen_indices).
    Zero-weight positive-value items are always taken.
    """
    weights, values = _validate(weights, values, capacity)
    if int(capacity) != capacity:
        raise ValueError("capacity must be an integer for 0/1 knapsack")
    if any(int(w) != w for w in weights):
        raise ValueError("weights must be integers for 0/1 knapsack")
    capacity = int(capacity); weights = [int(w) for w in weights]
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        w, v = weights[i - 1], values[i - 1]
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]
            if w <= c:
                dp[i][c] = max(dp[i][c], dp[i - 1][c - w] + v)
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(i - 1)
            c -= weights[i - 1]
    return dp[n][capacity], sorted(chosen)


def unbounded_knapsack(weights, values, capacity):
    """Best value with unlimited copies. Returns (best_value, counts)."""
    weights, values = _validate(weights, values, capacity)
    if int(capacity) != capacity or any(int(w) != w for w in weights):
        raise ValueError("weights and capacity must be integers")
    if any(w == 0 and v > 0 for w, v in zip(weights, values)):
        raise ValueError("zero-weight positive-value item makes value unbounded")
    capacity = int(capacity); weights = [int(w) for w in weights]
    dp = [0] * (capacity + 1)
    pick = [-1] * (capacity + 1)
    for c in range(1, capacity + 1):
        for i, (w, v) in enumerate(zip(weights, values)):
            if 0 < w <= c and dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
                pick[c] = i
    counts = [0] * len(weights)
    c = capacity
    while c > 0 and pick[c] != -1:
        i = pick[c]
        counts[i] += 1
        c -= weights[i]
    return dp[capacity], counts


def fractional_knapsack(weights, values, capacity):
    """Greedy by value density; items may be split.

    Returns (best_value, fractions) where fractions[i] in [0, 1].
    This is an upper bound on the 0/1 optimum.
    """
    weights, values = _validate(weights, values, capacity)
    order = sorted(range(len(weights)),
                   key=lambda i: (values[i] / weights[i] if weights[i] else float("inf")),
                   reverse=True)
    fractions = [0.0] * len(weights)
    remaining, total = float(capacity), 0.0
    for i in order:
        if weights[i] == 0:
            fractions[i] = 1.0
            total += values[i]
        elif remaining >= weights[i]:
            fractions[i] = 1.0
            remaining -= weights[i]
            total += values[i]
        elif remaining > 0:
            fractions[i] = remaining / weights[i]
            total += values[i] * fractions[i]
            remaining = 0.0
    return total, fractions

"""Rod cutting by dynamic programming.

Given prices[i] = price of a piece of length i+1, cut a rod of length n
into pieces (unlimited pieces of each length) to maximise revenue.
Classic CLRS problem solved bottom-up in O(n^2) time, O(n) space,
with reconstruction of the optimal cuts.
"""

def _validate(prices, n):
    if not isinstance(prices, (list, tuple)) or len(prices) == 0:
        raise ValueError("prices must be a non-empty list of numbers")
    for p in prices:
        if isinstance(p, bool) or not isinstance(p, (int, float)):
            raise ValueError("every price must be a number")
        if p < 0:
            raise ValueError("prices must be non-negative")
    if n is None:
        n = len(prices)
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("n must be an integer")
    if n < 0:
        raise ValueError("n must be non-negative")
    return list(prices), n

def _solve(prices, n):
    # revenue[j] best for length j; first_cut[j] length of first piece
    revenue = [0.0] * (n + 1)
    first_cut = [0] * (n + 1)
    for j in range(1, n + 1):
        best, best_len = float("-inf"), 1
        for length in range(1, min(j, len(prices)) + 1):
            cand = prices[length - 1] + revenue[j - length]
            if cand > best:
                best, best_len = cand, length
        revenue[j], first_cut[j] = best, best_len
    return revenue, first_cut

def revenue_table(prices, n=None):
    """Best revenue for every rod length 0..n as a list."""
    prices, n = _validate(prices, n)
    revenue, _ = _solve(prices, n)
    # keep ints tidy when all prices are ints
    if all(isinstance(p, int) for p in prices):
        revenue = [int(r) for r in revenue]
    return revenue

def optimal_cuts(prices, n=None):
    """List of piece lengths in one optimal cutting (sums to n)."""
    prices, n = _validate(prices, n)
    _, first_cut = _solve(prices, n)
    cuts, remaining = [], n
    while remaining > 0:
        piece = first_cut[remaining]
        cuts.append(piece)
        remaining -= piece
    return cuts

def max_revenue(prices, n=None):
    """Return (best_revenue, optimal_cuts) for a rod of length n."""
    prices, n = _validate(prices, n)
    revenue, first_cut = _solve(prices, n)
    cuts, remaining = [], n
    while remaining > 0:
        piece = first_cut[remaining]
        cuts.append(piece)
        remaining -= piece
    best = revenue[n]
    if all(isinstance(p, int) for p in prices):
        best = int(best)
    return best, cuts

def greedy_cut(prices, n=None):
    """Greedy by best price-per-unit density; may be suboptimal.

    Returns (revenue, cuts). Useful to show why DP is needed.
    """
    prices, n = _validate(prices, n)
    order = sorted(range(1, len(prices) + 1),
                   key=lambda L: prices[L - 1] / L, reverse=True)
    cuts, remaining, total = [], n, 0
    for length in order:
        while remaining >= length:
            cuts.append(length)
            remaining -= length
            total += prices[length - 1]
    return total, cuts

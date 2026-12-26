"""Coin change by dynamic programming.

Two classic questions about making an amount from coin
denominations (unlimited coins of each):

* :func:`min_coin_change` -- fewest coins that sum to the amount,
  plus one optimal set of coins.  Greedy (largest coin first) is
  *not* always optimal -- with coins [1, 3, 4] making 6, greedy
  gives 4+1+1 (3 coins) but 3+3 needs only 2 -- so this uses DP
  over amounts: ``best[x] = 1 + min(best[x - coin])``.
* :func:`count_ways` -- how many distinct combinations (order does
  not matter) sum to the amount, DP over coin types so each
  combination is counted once.
"""

__all__ = ["min_coin_change", "count_ways"]


def _validate(coins, amount):
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise ValueError(f"amount must be an int, got {amount!r}")
    if amount < 0:
        raise ValueError(f"amount must be >= 0, got {amount}")
    if coins is None or isinstance(coins, (str, bytes)):
        raise ValueError("coins must be an iterable of positive ints")
    try:
        coin_list = list(coins)
    except TypeError:
        raise ValueError("coins must be an iterable of positive ints") from None
    if not coin_list:
        raise ValueError("coins must contain at least one denomination")
    for coin in coin_list:
        if isinstance(coin, bool) or not isinstance(coin, int):
            raise ValueError(f"coin denominations must be ints, got {coin!r}")
        if coin <= 0:
            raise ValueError(f"coin denominations must be > 0, got {coin}")
    return sorted(set(coin_list))


def min_coin_change(coins, amount):
    """Return ``(num_coins, coins_used)`` for the fewest-coin solution.

    ``coins_used`` is sorted descending.  If the amount cannot be
    formed at all, returns ``(None, [])``.  Amount 0 needs no coins:
    ``(0, [])``.
    """
    denominations = _validate(coins, amount)
    unreachable = amount + 1  # more coins than any real solution
    best = [unreachable] * (amount + 1)
    choice = [None] * (amount + 1)
    best[0] = 0
    for x in range(1, amount + 1):
        for coin in denominations:
            if coin > x:
                break
            if best[x - coin] + 1 < best[x]:
                best[x] = best[x - coin] + 1
                choice[x] = coin
    if best[amount] == unreachable:
        return None, []
    used, x = [], amount
    while x > 0:
        used.append(choice[x])
        x -= choice[x]
    return best[amount], sorted(used, reverse=True)


def count_ways(coins, amount):
    """Return how many combinations of coins sum to ``amount``.

    Order does not matter (1+2 and 2+1 are one way).  Amount 0 has
    exactly one way: use no coins.
    """
    denominations = _validate(coins, amount)
    ways = [0] * (amount + 1)
    ways[0] = 1
    for coin in denominations:  # coin-outer loop avoids permutations
        for x in range(coin, amount + 1):
            ways[x] += ways[x - coin]
    return ways[amount]

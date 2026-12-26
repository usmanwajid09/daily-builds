"""Demo: fewest coins (where greedy fails) and counting combinations."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coin_change_dp.coin_change_dp import count_ways, min_coin_change


def main():
    # Greedy would take 4+1+1 (3 coins); DP finds 3+3.
    count, used = min_coin_change([1, 3, 4], 6)
    print(f"coins [1, 3, 4], amount 6: {count} coins -> {used}")

    count, used = min_coin_change([1, 5, 10, 25], 63)
    print(f"US coins, amount 63: {count} coins -> {used}")

    count, used = min_coin_change([2, 4], 7)
    print(f"coins [2, 4], amount 7: impossible -> ({count}, {used})")

    print(f"ways to make 10 from [2, 5, 3, 6]: {count_ways([2, 5, 3, 6], 10)}")
    print(f"ways to make 100 from US coins: {count_ways([1, 5, 10, 25], 100)}")


if __name__ == "__main__":
    main()

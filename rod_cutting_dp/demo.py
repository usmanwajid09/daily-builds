"""Demo: classic CLRS rod-cutting prices."""
from rod_cutting_dp import max_revenue, greedy_cut, revenue_table

def main():
    prices = [1, 5, 8, 9, 10, 17, 17, 20, 24, 30]  # lengths 1..10
    print("prices by length:", {i + 1: p for i, p in enumerate(prices)})
    print("revenue table 0..10:", revenue_table(prices))
    for n in (4, 7, 10):
        revenue, cuts = max_revenue(prices, n)
        g_rev, g_cuts = greedy_cut(prices, n)
        print(f"n={n}: optimal revenue={revenue} cuts={cuts} "
              f"(greedy revenue={g_rev} cuts={g_cuts})")
    revenue, cuts = max_revenue(prices, 10)
    print(f"Headline: rod length 10 -> max revenue {revenue} with cuts {cuts}")

if __name__ == "__main__":
    main()

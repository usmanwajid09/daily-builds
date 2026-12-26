import pytest
from rod_cutting_dp import max_revenue, optimal_cuts, revenue_table, greedy_cut

PRICES = [1, 5, 8, 9, 10, 17, 17, 20, 24, 30]

def test_clrs_n4():
    assert max_revenue(PRICES, 4) == (10, [2, 2])

def test_clrs_n7():
    revenue, cuts = max_revenue(PRICES, 7)
    assert revenue == 18 and sum(cuts) == 7

def test_clrs_n10():
    assert max_revenue(PRICES, 10) == (30, [10])

def test_default_n_is_len_prices():
    assert max_revenue(PRICES) == max_revenue(PRICES, 10)

def test_zero_length():
    assert max_revenue(PRICES, 0) == (0, [])

def test_n_longer_than_prices():
    revenue, cuts = max_revenue([2, 5], 5)  # 2+2+1 -> 5+5+2
    assert revenue == 12 and sum(cuts) == 5

def test_revenue_table():
    table = revenue_table(PRICES)
    assert table[0] == 0 and table[4] == 10 and len(table) == 11
    assert table == sorted(table)  # non-decreasing for these prices

def test_optimal_cuts_sum_and_value():
    cuts = optimal_cuts(PRICES, 8)
    assert sum(cuts) == 8
    assert sum(PRICES[c - 1] for c in cuts) == max_revenue(PRICES, 8)[0]

def test_single_price():
    assert max_revenue([3], 4) == (12, [1, 1, 1, 1])

def test_float_prices():
    revenue, cuts = max_revenue([1.5, 2.5], 2)
    assert revenue == 3.0 and cuts == [1, 1]

def test_greedy_never_beats_optimal():
    for n in range(0, 11):
        assert greedy_cut(PRICES, n)[0] <= max_revenue(PRICES, n)[0]

def test_empty_prices_rejected():
    with pytest.raises(ValueError):
        max_revenue([], 3)

def test_negative_price_rejected():
    with pytest.raises(ValueError):
        max_revenue([1, -2], 2)

def test_negative_n_rejected():
    with pytest.raises(ValueError):
        max_revenue(PRICES, -1)

def test_non_integer_n_rejected():
    with pytest.raises(ValueError):
        max_revenue(PRICES, 2.5)

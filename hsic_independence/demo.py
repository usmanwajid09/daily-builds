"""Tests independence for independent, linear, and quadratic relationships."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hsic_independence.hsic_independence import HSICIndependenceTest


def main():
    rng = np.random.default_rng(42)
    n = 150
    x = rng.normal(size=n)
    cases = [
        ("independent  Y ~ N(0,1)", rng.normal(size=n)),
        ("linear       Y = 2X + noise", 2.0 * x + rng.normal(scale=0.5, size=n)),
        ("quadratic    Y = X^2 + noise (corr ~ 0)",
         x ** 2 + rng.normal(scale=0.3, size=n)),
    ]
    print(f"HSIC independence test, n={n}, 500 permutations")
    for label, y in cases:
        test = HSICIndependenceTest(n_permutations=500, random_state=0).fit(x, y)
        print(f"  {label:42s} HSIC={test.statistic_:.5f}  "
              f"p={test.p_value_:.3f}  corr={np.corrcoef(x, y)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()

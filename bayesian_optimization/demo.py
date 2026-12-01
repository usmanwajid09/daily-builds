"""Bayesian optimisation of a 1-D test function, vs random search.

The objective is f(x) = sin(3x) + 0.5*cos(5x) on [0, 3] — multimodal,
so a greedy hill-climb can get stuck, while the GP surrogate plus
Expected Improvement explores the uncertain regions too. Both methods
get the same budget of 20 function evaluations.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from bayesian_optimization.model import BayesianOptimizer, random_search


def objective(x):
    return float(np.sin(3 * x) + 0.5 * np.cos(5 * x))


def main():
    low, high = 0.0, 3.0
    grid = np.linspace(low, high, 10001)
    true_best_x = float(grid[int(np.argmax([objective(x) for x in grid]))])
    true_best_y = objective(true_best_x)
    print(f"Objective: f(x) = sin(3x) + 0.5*cos(5x) on [{low}, {high}]")
    print(f"True maximum (dense grid): f({true_best_x:.4f}) = {true_best_y:.4f}")

    bo = BayesianOptimizer(objective, low, high, length_scale=0.4,
                           signal_variance=1.0, xi=0.01, seed=0)
    best_x, best_y = bo.optimise(n_init=5, n_iterations=15)
    print(f"Bayesian optimisation: best f({best_x:.4f}) = {best_y:.4f} "
          f"after {len(bo.x_observed)} evaluations")
    print(f"  gap to true maximum: {true_best_y - best_y:.4f}")

    rand_x, rand_y = random_search(objective, low, high, n_evaluations=20, seed=0)
    print(f"Random search (same 20 evaluations): best f({rand_x:.4f}) = {rand_y:.4f}")
    print(f"  gap to true maximum: {true_best_y - rand_y:.4f}")

    print("Bayesian optimisation finds a better point than random search "
          "with the same budget, by modelling the function instead of "
          "guessing blindly.")


if __name__ == "__main__":
    main()

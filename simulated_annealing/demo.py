"""Demo: simulated annealing on the sphere and Rastrigin functions.

Both have their global minimum of 0 at the origin; Rastrigin adds many
local minima, so it is the real test of the annealing schedule.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from simulated_annealing.model import rastrigin, simulated_annealing, sphere


def main():
    result = simulated_annealing(
        sphere, bounds=[(-5, 5)] * 5, iterations=20000,
        temp0=5.0, cooling_rate=0.9995, seed=0)
    print("Sphere (5-D), global minimum 0 at the origin:")
    print(f"  best value: {result['fun']:.6f}")
    print(f"  best point: {np.round(result['x'], 4).tolist()}")
    print(f"  distance from origin: {np.linalg.norm(result['x']):.6f}")
    print(f"  evaluations: {result['n_evaluations']}")

    result = simulated_annealing(
        rastrigin, bounds=[(-5.12, 5.12)] * 2, iterations=40000,
        temp0=10.0, cooling_rate=0.9997, step_size=0.3, seed=1)
    print("Rastrigin (2-D), global minimum 0 at the origin:")
    print(f"  best value: {result['fun']:.6f}")
    print(f"  best point: {np.round(result['x'], 4).tolist()}")
    print(f"  distance from origin: {np.linalg.norm(result['x']):.6f}")
    print(f"  evaluations: {result['n_evaluations']}")
    print(f"  best value after 1,000 iters:  {result['history'][999]:.4f}")
    print(f"  best value after 10,000 iters: {result['history'][9999]:.4f}")


if __name__ == "__main__":
    main()

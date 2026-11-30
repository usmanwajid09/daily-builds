"""Demo: particle swarm optimisation on sphere and Rastrigin.

Both have their global minimum of 0 at the origin; Rastrigin adds many
local minima, so it is the real test of the swarm.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from particle_swarm_optimizer.model import (
    ParticleSwarmOptimizer,
    rastrigin,
    sphere,
)


def main():
    pso = ParticleSwarmOptimizer(sphere, bounds=[(-5, 5)] * 5,
                                 n_particles=30, seed=0)
    best_x, best_value = pso.optimize(iterations=200)
    print("Sphere (5-D), global minimum 0 at the origin:")
    print(f"  best value: {best_value:.6e}")
    print(f"  best point: {np.round(best_x, 4).tolist()}")
    print(f"  distance from origin: {np.linalg.norm(best_x):.6e}")
    print(f"  evaluations: {pso.n_particles * (1 + 200)}")
    print(f"  best after 10 iters:  {pso.history[10]:.4f}")
    print(f"  best after 100 iters: {pso.history[100]:.6e}")

    pso = ParticleSwarmOptimizer(rastrigin, bounds=[(-5.12, 5.12)] * 2,
                                 n_particles=40, seed=1)
    best_x, best_value = pso.optimize(iterations=200)
    print("Rastrigin (2-D), global minimum 0 at the origin:")
    print(f"  best value: {best_value:.6e}")
    print(f"  best point: {np.round(best_x, 4).tolist()}")
    print(f"  distance from origin: {np.linalg.norm(best_x):.6e}")
    print(f"  evaluations: {pso.n_particles * (1 + 200)}")


if __name__ == "__main__":
    main()

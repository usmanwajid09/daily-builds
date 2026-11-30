# particle_swarm_optimizer

Particle swarm optimisation (PSO) for continuous functions. A swarm of
particles flies through the search space; each particle's velocity blends
three pulls — its own inertia, the pull toward the best point it has
personally seen, and the pull toward the best point any particle has
seen — with velocities clamped so the swarm explores without exploding
out of bounds.

- `ParticleSwarmOptimizer(func, bounds, ...)` — `optimise()` runs the
  swarm and returns `(best_x, best_value)`; `history` tracks the best
  value after each iteration (it never increases).
- `sphere(x)` — sum of squares, minimum 0 at the origin.
- `rastrigin(x)` — minimum 0 at the origin with many local minima; the
  real test of the swarm.

## Run

```bash
python particle_swarm_optimizer/demo.py
```

## Demo output

```text
Sphere (5-D), global minimum 0 at the origin:
  best value: 3.871734e-17
  best point: [0.0, 0.0, -0.0, 0.0, 0.0]
  distance from origin: 6.222326e-09
  evaluations: 6030
  best after 10 iters:  0.0279
  best after 100 iters: 4.043533e-09
Rastrigin (2-D), global minimum 0 at the origin:
  best value: 0.000000e+00
  best point: [0.0, 0.0]
  distance from origin: 1.023800e-09
  evaluations: 8040
```

The swarm converges to the true optimum of 0 on both benchmarks (the
Rastrigin value is exactly 0.0 in float64 because the best point is within
~1e-9 of the origin, where `cos(2*pi*x)` rounds to 1).

## Tests

```bash
python -m pytest tests/test_particle_swarm_optimizer.py -v
```

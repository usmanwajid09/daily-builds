# simulated_annealing

Simulated annealing — global optimisation by controlled random search.
A candidate is perturbed, always accepted when it improves the objective,
and accepted with probability `exp(-delta / T)` when it is worse, so the
search escapes local minima while hot and settles as the temperature cools
geometrically. The proposal size shrinks in proportion to the temperature,
so the search fine-tunes around the optimum at the end.

- `simulated_annealing(func, bounds, ...)` — minimise any callable over
  box bounds; returns the best point, best value, best-value history, and
  the number of function evaluations.
- `sphere(x)` — sum of squares, minimum 0 at the origin.
- `rastrigin(x)` — minimum 0 at the origin with many local minima; the
  real test of the annealing schedule.

## Run

```bash
python simulated_annealing/demo.py
```

## Demo output

```text
Sphere (5-D), global minimum 0 at the origin:
  best value: 0.000485
  best point: [-0.0064, 0.0106, 0.018, -0.0027, 0.0001]
  distance from origin: 0.022015
  evaluations: 20001
Rastrigin (2-D), global minimum 0 at the origin:
  best value: 0.031973
  best point: [0.0119, -0.0045]
  distance from origin: 0.012697
  evaluations: 40001
  best value after 1,000 iters:  1.6546
  best value after 10,000 iters: 0.0320
```

Both benchmarks land within ~0.03 of the true optimum of 0.

## Tests

```bash
python -m pytest tests/test_simulated_annealing.py -v
```

# differential_evolution

**Differential evolution** (Storn & Price, 1997), built from scratch
with numpy only — a population-based, derivative-free global optimiser
for multimodal, non-convex problems.

## What it does

- **DE/rand/1/bin**: each generation, every population member is
  challenged by a trial vector built as `x_r1 + F·(x_r2 − x_r3)`,
  binomially crossed with the target (`CR`), with at least one mutant
  component guaranteed. The better of target and trial survives.
- **Bounds**: trial vectors are clipped back into the box.
- **Early stop**: halts when the population's function-value spread
  drops below `tol`.
- **Polish**: an optional coordinate-refinement pass shrinks a step
  size around the best point for a final local improvement.
- **Benchmarks**: `sphere`, `rastrigin` and `ackley`, all with global
  minimum 0 at the origin.

## How to run

```bash
python differential_evolution/demo.py
python -m pytest tests/test_differential_evolution.py -v
```

## Example output

```
Sphere (5-D), bounds [-5.12, 5.12]^5, global minimum 0:
  DE best: 9.352e-23 at [-8.600e-13, 6.048e-12, -6.386e-12, 2.180e-13, -3.922e-12]
  generations: 119, function evaluations: 9530
Rastrigin (5-D), bounds [-5.12, 5.12]^5, global minimum 0:
  DE best: 0.000000 at [2.450e-09, -1.387e-09, 1.882e-09, 1.486e-09, 1.871e-09]
  generations: 300, function evaluations: 23145
  first generation best: 43.285, final best (after polish): 0.000000
  random search with the same 23145 evaluations: 9.668
```

## Notes

- Population size is `pop_size * d` (15 per dimension by default).
- `F` must be in (0, 2], `CR` in [0, 1]; invalid bounds or parameters
  raise `ValueError`. The result dict reports `x`, `fun`, `nfev`,
  `niter`, the per-generation `history`, and `success`.

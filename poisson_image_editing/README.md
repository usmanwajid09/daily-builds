# poisson_image_editing

Seamless cloning (Pérez, Gangnet & Blake, 2003): paste a masked region of a
source image into a target so the region keeps the source's *gradients*
(texture, shading) while its boundary values match the target — no visible
seam, unlike a naive copy-paste.

For each masked pixel `p` this solves the Poisson equation
`4·f_p − Σ f_q = 4·s_p − Σ s_q` over 4-neighbours `q`, where `s` is the
source and neighbours outside the mask contribute known target values.

## Usage

```python
from poisson_image_editing.poisson_image_editing import seamless_clone
result, info = seamless_clone(source, target, mask, offset=(15, 25),
                              tol=1e-5, return_info=True)
```

- Grayscale `HxW` or colour `HxWx3`, `uint8` or float; output matches the
  target's scale. Pixels outside the mask are exactly the target.
- `mask` is boolean, matching the source's `HxW`; `offset=(dy, dx)` places
  the source on the target, cropping any overflow.
- Solver: vectorised Jacobi or red-black Gauss–Seidel (`method=`), stopping
  when the largest per-iteration update drops below `tol`. Gauss–Seidel
  converges roughly twice as fast. Large masks need many iterations —
  `info["iterations"]` / `info["final_change"]` report what happened.
- `poisson_solve` is exposed for same-size inputs when you want the raw
  float solution plus convergence stats.

Run `demo.py` to compare the boundary jump of a naive paste vs the clone;
tests live in `tests/test_poisson_image_editing.py`.

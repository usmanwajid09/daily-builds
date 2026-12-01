# Mixture-of-Gaussians Background Model

Per-pixel Mixture-of-Gaussians background subtraction, after
Stauffer & Grimson (numpy only). Each pixel is modelled by K
Gaussians (weight, mean, variance). A pixel is foreground when its
value matches none of the Gaussians that currently describe the
background — the highest-ranked Gaussians (by weight / standard
deviation) whose cumulative weight exceeds a threshold.

Each frame, matched Gaussians update their mean and variance with
learning rate `alpha` and gain weight; unmatched ones decay. A pixel
that matches nothing gets its weakest Gaussian replaced by one
centred on the new value, so a stopped object is slowly absorbed
into the background.

## Run

```bash
python background_model_mog/demo.py
python -m pytest tests/test_background_model_mog.py -q
```

## Example

```python
from background_model_mog import MoGBackgroundModel

model = MoGBackgroundModel(60, 80, n_gaussians=3, alpha=0.05, match_sigma=3.0)
for frame in frames:            # first frame initialises the model
    foreground_mask = model.update(frame)
```

Demo on a synthetic 30-frame 60×80 sequence: a static noisy
background (~100) for 20 frames, then a bright 12×12 square (200)
moving right.

## Example output

```
frames: 30 of 60x80; first 20 static (training), square moves from frame 20
foreground px on last training frame (19): 0 (0.00% false positives)
frame 20: foreground 144 px (true square: 144 px)
frame 24: foreground 144 px (true square: 144 px)
frame 29: foreground 144 px (true square: 144 px)
IoU vs true square on frame 29: 1.000
After training, the static background is almost entirely background; the moving square is detected as foreground.
```

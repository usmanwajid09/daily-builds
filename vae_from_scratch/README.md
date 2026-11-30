# vae_from_scratch

A variational autoencoder built from scratch with numpy only — no torch,
no TensorFlow. A one-hidden-layer encoder maps a 2-D point to a Gaussian
in a 2-D latent space (mean and log-variance); the reparameterisation trick
samples a latent code, and a one-hidden-layer decoder reconstructs the
point. Training minimises reconstruction error plus the KL divergence to
a standard-normal prior, with all gradients derived by hand and Adam
optimisation.

- `VAE(input_dim, hidden_dim, latent_dim)` — `encode()`, `decode()`,
  `reconstruct()` (posterior mean, no sampling noise), `sample()` (prior
  → decoder), `loss_and_grads()` (full hand-derived gradients),
  `loss_terms()`, `fit()`.
- `make_blobs_2d()` — three Gaussian blobs in the plane (std 0.5), the
  demo data.

## Run

```bash
python vae_from_scratch/demo.py
```

## Demo output

Trains 300 epochs on 600 blob points:

```text
Data: 600 points in 2-D, three blobs centred at [[-2.0, -2.0], [2.0, -2.0], [0.0, 2.0]]
Data variance (mean-predictor MSE): 6.7427
Before training: total loss 7.5801 (recon 6.7429, KL 0.8372)
Training loss: first epoch 6.8244, final epoch 2.2357
After training:  total loss 1.9937 (recon 0.4559, KL 1.5378)
Samples: 200 fresh points from the prior
  mean distance to nearest blob centre: 0.7454 (blob std is 0.5)
  fraction within 1.0 of a centre: 0.67
  mean distance to nearest training point: 0.1691
  samples identical to a training point: 0
  first 5 samples:
    [-0.961, -0.038]
    [1.195, -0.106]
    [-0.133, 1.982]
    [-2.025, -2.013]
    [-0.356, 0.163]
```

Reconstruction error falls from 6.74 (no better than predicting the data
mean) to 0.46 — below the 0.5 within-blob variance, so the model captures
which blob a point belongs to and some of its position inside the blob.
Fresh samples land near the blob centres (two-thirds within 1.0) without
copying any training point.

## Tests

```bash
python -m pytest tests/test_vae_from_scratch.py -v
```

The test suite includes a numerical gradient check of the hand-derived
VAE gradients (worst relative error ~2e-09, i.e. floating-point noise).

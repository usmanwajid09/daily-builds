"""Demo: VAE from scratch on synthetic 2-D blobs.

Trains on 600 points from three Gaussian blobs, then reports the
reconstruction error before/after training, the KL term, and fresh samples
drawn from the prior — which should land near the blobs without copying
any training point.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from vae_from_scratch.model import VAE, make_blobs_2d


def main():
    X, centres = make_blobs_2d(n=600, seed=0)
    print(f"Data: {X.shape[0]} points in 2-D, three blobs centred at "
          f"{centres.tolist()}")
    print(f"Data variance (mean-predictor MSE): "
          f"{float(np.mean(np.sum((X - X.mean(axis=0)) ** 2, axis=1))):.4f}")

    vae = VAE(input_dim=2, hidden_dim=16, latent_dim=2, seed=0)
    total, recon, kl = vae.loss_terms(X)
    print(f"Before training: total loss {total:.4f} "
          f"(recon {recon:.4f}, KL {kl:.4f})")
    losses = vae.fit(X, epochs=300, batch_size=64, lr=0.005)
    total, recon, kl = vae.loss_terms(X)
    print(f"Training loss: first epoch {losses[0]:.4f}, "
          f"final epoch {losses[-1]:.4f}")
    print(f"After training:  total loss {total:.4f} "
          f"(recon {recon:.4f}, KL {kl:.4f})")

    samples = vae.sample(200, seed=1)
    dists = np.min(
        np.linalg.norm(samples[:, None, :] - centres[None, :, :], axis=2),
        axis=1)
    print(f"Samples: {samples.shape[0]} fresh points from the prior")
    print(f"  mean distance to nearest blob centre: {dists.mean():.4f} "
          f"(blob std is 0.5)")
    print(f"  fraction within 1.0 of a centre: {(dists < 1.0).mean():.2f}")
    nearest = np.min(
        np.linalg.norm(samples[:, None, :] - X[None, :, :], axis=2), axis=1)
    print(f"  mean distance to nearest training point: {nearest.mean():.4f}")
    print(f"  samples identical to a training point: "
          f"{int(np.sum(nearest == 0))}")
    print("  first 5 samples:")
    for point in np.round(samples[:5], 3):
        print(f"    {point.tolist()}")


if __name__ == "__main__":
    main()

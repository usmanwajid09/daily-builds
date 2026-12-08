"""PPCA recovers a 2D latent subspace inside noisy 5D data."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from probabilistic_pca.probabilistic_pca import ProbabilisticPCA


def main():
    rng = np.random.default_rng(42)
    W_true = rng.normal(size=(5, 2))
    Z = rng.normal(size=(300, 2))
    X = Z @ W_true.T + np.array([1, -2, 0, 3, 1]) + rng.normal(scale=0.3, size=(300, 5))
    model = ProbabilisticPCA(n_components=2).fit(X)
    recon_err = float(np.mean((X - model.reconstruct(X)) ** 2))
    print(f"PPCA noise variance: {model.noise_variance_:.4f} (true 0.0900)")
    print(f"Mean log-likelihood: {model.log_likelihood(X):.4f} after {model.n_iter_} EM iterations")
    print(f"Reconstruction MSE: {recon_err:.4f}")


if __name__ == "__main__":
    main()

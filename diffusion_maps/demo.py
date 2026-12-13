"""Demo: diffusion distance is small within a cluster, large between."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from diffusion_maps.diffusion_maps import DiffusionMaps


def main():
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal([0, 0], 0.5, (60, 2)), rng.normal([5, 5], 0.5, (60, 2))])
    y = np.repeat([0, 1], 60)
    model = DiffusionMaps(n_components=2, alpha=0.5, t=1)
    emb = model.fit_transform(X)
    print("embedding shape:", emb.shape)
    print("eigenvalues:", np.round(model.eigenvalues_, 4))
    print("Markov row sums (first 3):", np.round(model.markov_matrix_.sum(axis=1)[:3], 6))
    print(f"diffusion distance within cluster 0 (points 0,1):   {model.diffusion_distance(0, 1):.4f}")
    print(f"diffusion distance between clusters (points 0,60): {model.diffusion_distance(0, 60):.4f}")
    print(f"cluster 0 embedding mean: {np.round(emb[y == 0].mean(axis=0), 4)}")
    print(f"cluster 1 embedding mean: {np.round(emb[y == 1].mean(axis=0), 4)}")


if __name__ == "__main__":
    main()

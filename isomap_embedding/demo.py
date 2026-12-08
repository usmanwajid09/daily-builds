"""Isomap unrolls a Swiss-roll-like sheet to 2D."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isomap_embedding.isomap import Isomap


def main():
    rng = np.random.default_rng(42)
    t = rng.uniform(1.5 * np.pi, 4.5 * np.pi, 300)
    height = rng.uniform(0, 8, 300)
    X = np.column_stack([t * np.cos(t), height, t * np.sin(t)])
    iso = Isomap(n_components=2, n_neighbors=8)
    emb = iso.fit_transform(X)
    corr = max(abs(np.corrcoef(emb[:, j], t)[0, 1]) for j in range(2))
    print(f"Isomap embedding shape: {emb.shape}, stress: {iso.stress_:.4f}")
    print(f"max |corr(embedding dim, roll parameter t)|: {corr:.3f}")


if __name__ == "__main__":
    main()

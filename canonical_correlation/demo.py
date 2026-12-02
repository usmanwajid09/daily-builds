"""Builds two views of a shared latent signal, fits CCA, reports correlations."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from canonical_correlation.model import CanonicalCorrelationAnalysis

# Two views of the same 2 latent factors, plus independent noise:
# X (4 features) and Y (3 features) share the latent signal, so the
# first canonical correlations should be close to 1.


def make_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    n = 300
    z = rng.normal(size=(n, 2))
    a = np.array([[1.0, 0.2], [0.3, 1.0], [0.8, -0.4], [-0.2, 0.9]])
    b = np.array([[1.0, 0.1], [0.2, 1.0], [0.7, 0.5]])
    x = z @ a.T + rng.normal(scale=0.3, size=(n, 4))
    y = z @ b.T + rng.normal(scale=0.3, size=(n, 3))
    return x, y


def main():
    x, y = make_data()
    model = CanonicalCorrelationAnalysis(n_components=2).fit(x, y)
    xc, yc = model.transform(x, y)
    print("Canonical Correlation Analysis (2 components)")
    print(f"Samples: {len(x)}, X features: {x.shape[1]}, Y features: {y.shape[1]}")
    print("Canonical correlations:",
          np.round(model.canonical_correlations_, 3).tolist())
    print("Mean held-out-style score (train canonical variates):",
          f"{model.score(x, y):.3f}")
    print("Correlation of 1st canonical variate pair:",
          f"{np.corrcoef(xc[:, 0], yc[:, 0])[0, 1]:.3f}")
    print("Correlation of 2nd canonical variate pair:",
          f"{np.corrcoef(xc[:, 1], yc[:, 1])[0, 1]:.3f}")
    print("Correlation between raw X[:, 0] and Y[:, 0] (for comparison):",
          f"{np.corrcoef(x[:, 0], y[:, 0])[0, 1]:.3f}")


if __name__ == "__main__":
    main()

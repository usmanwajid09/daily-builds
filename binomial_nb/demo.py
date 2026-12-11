"""Binomial NB on synthetic word-presence-like binary data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from binomial_nb.binomial_nb import BinomialNB

def main():
    rng = np.random.default_rng(42)
    p = np.array([[0.8, 0.7, 0.2, 0.1, 0.5, 0.3],
                  [0.1, 0.2, 0.8, 0.7, 0.4, 0.6]])
    y = rng.integers(0, 2, 600)
    X = (rng.random((600, 6)) < p[y]).astype(float)
    model = BinomialNB(alpha=1.0).fit(X[:400], y[:400])
    print(f"BinomialNB test accuracy: {model.score(X[400:], y[400:]):.3f}  "
          f"train accuracy: {model.score(X[:400], y[:400]):.3f}")
    print("feature_prob_ class 0:", np.round(model.feature_prob_[0], 3).tolist())
    print("feature_prob_ class 1:", np.round(model.feature_prob_[1], 3).tolist())

if __name__ == "__main__":
    main()

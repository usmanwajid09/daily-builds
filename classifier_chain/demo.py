"""Classifier chain on correlated multi-label data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from classifier_chain.classifier_chain import ClassifierChain

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(600, 4))
    y0 = (X[:, 0] + X[:, 1] + rng.normal(0, 0.5, 600) > 0).astype(float)
    y1 = (2 * y0 - 1 + 0.5 * X[:, 2] + rng.normal(0, 0.5, 600) > 0).astype(float)
    y2 = (2 * y1 - 1 - 0.5 * X[:, 3] + rng.normal(0, 0.5, 600) > 0).astype(float)
    Y = np.column_stack([y0, y1, y2])
    model = ClassifierChain().fit(X[:400], Y[:400])
    print(f"ClassifierChain test subset accuracy: {model.score(X[400:], Y[400:]):.3f}  "
          f"hamming loss: {model.hamming_loss(X[400:], Y[400:]):.3f}")
    print("First 5 predicted:", model.predict(X[400:405]).tolist(),
          "true:", Y[400:405].astype(int).tolist())

if __name__ == "__main__":
    main()

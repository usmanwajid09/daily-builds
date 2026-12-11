"""Label powerset on correlated multi-label data."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from label_powerset_classifier.label_powerset_classifier import LabelPowersetClassifier

def main():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(600, 4))
    y0 = (X[:, 0] + rng.normal(0, 0.4, 600) > 0).astype(float)
    y1 = (X[:, 1] + 1.5 * (2 * y0 - 1) + rng.normal(0, 0.4, 600) > 0).astype(float)
    y2 = (-X[:, 0] + X[:, 2] + rng.normal(0, 0.4, 600) > 0).astype(float)
    Y = np.column_stack([y0, y1, y2])
    model = LabelPowersetClassifier().fit(X[:400], Y[:400])
    print(f"LabelPowerset test subset accuracy: {model.score(X[400:], Y[400:]):.3f}  "
          f"hamming loss: {model.hamming_loss(X[400:], Y[400:]):.3f}  "
          f"combinations: {len(model.classes_)}")
    print("First 5 predicted:", model.predict(X[400:405]).tolist(),
          "true:", Y[400:405].astype(int).tolist())

if __name__ == "__main__":
    main()

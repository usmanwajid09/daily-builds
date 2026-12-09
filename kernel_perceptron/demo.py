"""Kernel perceptron (RBF) on XOR-like blobs."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kernel_perceptron.kernel_perceptron import KernelPerceptron

def main():
    rng = np.random.default_rng(42)
    centres = np.array([[0, 0], [3, 3], [0, 3], [3, 0]], dtype=float)
    X = np.vstack([rng.normal(c, 0.6, (50, 2)) for c in centres])
    y = np.array([0] * 100 + [1] * 100)
    perm = rng.permutation(len(y)); X, y = X[perm], y[perm]
    model = KernelPerceptron(kernel="rbf").fit(X[:160], y[:160])
    print(f"Kernel perceptron test accuracy: {model.score(X[160:], y[160:]):.3f}")
    print(f"Epochs: {model.n_iter_}  support points: {len(model.support_)}  "
          f"mistakes last epoch: {model.mistakes_history_[-1]}")
    print("First 5 predictions:", model.predict(X[160:165]).tolist(),
          "true:", y[160:165].tolist())

if __name__ == "__main__":
    main()

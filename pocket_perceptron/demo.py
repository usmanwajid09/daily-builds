"""Demo: pocket weights beat the plain perceptron on overlapping data."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from pocket_perceptron.pocket_perceptron import PocketPerceptron


def make_blobs(rng, n=200, overlap=1.6):
    """Two Gaussian blobs close enough that no line separates them."""
    pos = rng.normal(loc=[overlap, 0], scale=1.0, size=(n // 2, 2))
    neg = rng.normal(loc=[-overlap, 0], scale=1.0, size=(n // 2, 2))
    X = np.vstack([pos, neg])
    y = np.array([1] * (n // 2) + [0] * (n // 2))
    order = rng.permutation(n)
    return X[order], y[order]


def main():
    rng = np.random.default_rng(7)
    X, y = make_blobs(rng)
    model = PocketPerceptron(max_epochs=200).fit(X, y)
    final_pred = np.where(X @ model.final_coef_ + model.final_intercept_
                          >= 0, 1, 0)
    print(f"overlapping blobs: {len(y)} samples, "
          f"epochs run {model.n_iter_}")
    print(f"pocket weights accuracy : {model.pocket_score_:.3f} "
          f"(coef {np.round(model.coef_, 2)}, "
          f"intercept {model.intercept_:.2f})")
    print(f"final perceptron weights: "
          f"{np.mean(final_pred == y):.3f} accuracy -- the plain "
          "perceptron never settles on non-separable data")
    print(f"pocket score by epoch (first 5): "
          f"{[round(s, 3) for s in model.history_[:5]]}")

    # Separable data still converges perfectly, and early.
    X_sep = np.array([[2, 2], [3, 1], [2, 3], [-2, -1], [-3, -2], [-1, -3]],
                     dtype=float)
    y_sep = np.array(["yes", "yes", "yes", "no", "no", "no"])
    sep = PocketPerceptron().fit(X_sep, y_sep)
    print(f"\nseparable data: accuracy {sep.score(X_sep, y_sep):.3f} "
          f"after {sep.n_iter_} epochs, "
          f"predict([5, 5]) = {str(sep.predict([[5, 5]])[0])!r}")


if __name__ == "__main__":
    main()

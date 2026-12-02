"""Builds three well-separated 2D blobs, fits a radius classifier, reports accuracy."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from radius_neighbors_classifier.model import RadiusNeighborsClassifier

CENTRES = np.array([[0.0, 0.0], [5.0, 0.0], [2.5, 4.5]])


def make_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c, centre in enumerate(CENTRES):
        xs.append(rng.normal(centre, 0.4, size=(60, 2)))
        ys.append(np.full(60, c))
    x = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def main():
    x, y = make_data()
    split = int(0.8 * len(y))
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]

    model = RadiusNeighborsClassifier(radius=1.5, weights="distance",
                                      outlier_label=0).fit(x_train, y_train)
    accuracy = model.score(x_test, y_test)
    print("Radius Neighbours Classifier (radius=1.5, distance-weighted)")
    print(f"Train samples: {len(y_train)}, test samples: {len(y_test)}")
    print(f"Classes: {[int(c) for c in model.classes_]}")
    print(f"Test accuracy: {accuracy:.3f}")

    # A point far from every blob has no neighbours inside the radius.
    far = np.array([[100.0, 100.0]])
    print("Prediction for far-away point [100, 100]:",
          model.predict(far).tolist(), "(outlier label)")
    near = np.array([[0.1, -0.1]])
    print("Prediction for point near blob 0:", model.predict(near).tolist())
    print("Probabilities near blob 0:",
          np.round(model.predict_proba(near)[0], 3).tolist())


if __name__ == "__main__":
    main()

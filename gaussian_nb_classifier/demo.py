"""Demo: Gaussian Naive Bayes on three Gaussian blobs.

Class-conditional features really are (independent) Gaussians here, so
the model's assumptions hold exactly and accuracy should be high.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from gaussian_nb_classifier import GaussianNB


def make_data(seed=42, n_per_class=200):
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [3.0, 1.0], [1.0, 3.5]])
    scales = np.array([[1.0, 0.6], [0.7, 1.2], [1.1, 0.8]])
    X = np.vstack([rng.normal(m, s, size=(n_per_class, 2))
                   for m, s in zip(means, scales)])
    y = np.repeat(np.arange(3), n_per_class)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def main():
    X, y = make_data()
    X_train, y_train, X_test, y_test = X[:450], y[:450], X[450:], y[450:]
    clf = GaussianNB().fit(X_train, y_train)
    print("class priors:", np.round(clf.class_prior_, 3))
    print("class means:\n", np.round(clf.theta_, 3))
    print(f"train accuracy: {clf.score(X_train, y_train):.4f}")
    print(f"test accuracy: {clf.score(X_test, y_test):.4f}")
    proba = clf.predict_proba(X_test[:3])
    print("first 3 test posteriors:\n", np.round(proba, 4))


if __name__ == "__main__":
    main()

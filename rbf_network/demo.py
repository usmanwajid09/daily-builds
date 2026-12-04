"""Demo: RBF network classifies synthetic 2-D blobs.

Three Gaussian blobs (std 0.8) with centres 4 units apart overlap a
little, so a nearest-centroid rule is not perfect — the RBF network
should still score well above 90%.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from rbf_network.model import RBFNetwork, make_blobs


def main():
    X_train, y_train = make_blobs(n=300, seed=0)
    X_test, y_test = make_blobs(n=150, seed=99)
    print(f"Train: {X_train.shape}, test: {X_test.shape} "
          f"(3 blobs, chance = 33%)")

    net = RBFNetwork(n_centres=12, ridge=1.0, seed=0)
    net.fit(X_train, y_train)
    print(f"Centres found: {net.centres_.shape}")
    print(f"Widths: min {net.widths_.min():.3f}, "
          f"mean {net.widths_.mean():.3f}, max {net.widths_.max():.3f}")
    print(f"Train accuracy: {net.accuracy(X_train, y_train):.3f}")
    print(f"Test accuracy:  {net.accuracy(X_test, y_test):.3f}")

    # nearest-centroid baseline for comparison (cluster ids are mapped
    # to their majority training label first — ids != labels)
    from rbf_network.model import kmeans
    centres, train_labels = kmeans(X_train, 3, seed=0)
    cluster_to_class = {}
    for j in range(3):
        members = y_train[train_labels == j]
        cluster_to_class[j] = int(np.bincount(members).argmax())
    d = np.linalg.norm(X_test[:, None, :] - centres[None, :, :], axis=2)
    base_preds = np.array([cluster_to_class[j]
                           for j in np.argmin(d, axis=1)])
    base = float(np.mean(base_preds == y_test))
    print(f"Nearest-centroid baseline test accuracy: {base:.3f}")

    print("First 5 test points (true -> predicted -> scores):")
    scores = net.decision_function(X_test[:5])
    for i in range(5):
        print(f"  true={y_test[i]}  pred={net.predict(X_test[i:i + 1])[0]}  "
              f"scores=[{scores[i, 0]:+.2f}, {scores[i, 1]:+.2f}, "
              f"{scores[i, 2]:+.2f}]")


if __name__ == "__main__":
    main()

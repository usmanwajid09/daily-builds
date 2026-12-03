import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Demo: ELM classifier on synthetic 2-D blobs (3 classes)."""
import numpy as np

from elm_classifier.model import ELMClassifier, make_blobs


def main():
    X_train, y_train = make_blobs(n_per_class=150, std=0.8, seed=42)
    X_test, y_test = make_blobs(n_per_class=60, std=0.8, seed=7)

    clf = ELMClassifier(n_hidden=100, alpha=1.0, activation="tanh",
                        random_state=0)
    clf.fit(X_train, y_train)

    train_acc = clf.score(X_train, y_train)
    y_pred = clf.predict(X_test)
    test_acc = float(np.mean(y_pred == y_test))
    print("ELM classifier: %d hidden tanh units, ridge alpha=%.1f"
          % (clf.n_hidden, clf.alpha))
    print("Train: %d samples, Test: %d samples, %d classes"
          % (len(y_train), len(y_test), len(clf.classes_)))
    print("Train accuracy: %.4f (%d/%d)"
          % (train_acc, int(train_acc * len(y_train)), len(y_train)))
    print("Test accuracy:  %.4f (%d/%d)"
          % (test_acc, int(test_acc * len(y_test)), len(y_test)))
    print()
    print("Per-class test accuracy:")
    for c in clf.classes_:
        mask = y_test == c
        acc = float(np.mean(y_pred[mask] == y_test[mask]))
        print("  class %d: %.4f (%d/%d correct)"
              % (c, acc, int(acc * mask.sum()), mask.sum()))
    print()
    print("Confusion counts (rows = true, cols = predicted):")
    n = len(clf.classes_)
    conf = np.zeros((n, n), dtype=int)
    for t, p in zip(y_test, y_pred):
        conf[t, p] += 1
    print("        pred 0  pred 1  pred 2")
    for i, row in enumerate(conf):
        print("  true %d: %5d %7d %7d" % (i, row[0], row[1], row[2]))
    print()
    print("Example probabilities (first 3 test points):")
    for i in range(3):
        probs = clf.predict_proba(X_test[i:i + 1])[0]
        print("  point %d (true %d): %s -> predicted %d"
              % (i, y_test[i],
                 " ".join("%.3f" % p for p in probs), y_pred[i]))


if __name__ == "__main__":
    main()

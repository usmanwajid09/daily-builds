"""Trains SGD classifiers (log loss and hinge) on a synthetic 2-D problem and reports accuracy."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from sgd_classifier.model import SGDClassifier


def make_data(seed: int = 42, n: int = 400):
    rng = np.random.default_rng(seed)
    # Two overlapping Gaussians; the boundary x0 + 2*x1 = 0 is learnable
    # but not trivially separable, so both losses have real work to do.
    x = rng.normal(0, 1, size=(n, 2))
    y = (x[:, 0] + 2.0 * x[:, 1] > 0).astype(int)
    return x, y


def main():
    x, y = make_data()
    split = int(0.8 * len(y))
    x_train, y_train = x[:split], y[:split]
    x_test, y_test = x[split:], y[split:]

    for loss in ("log_loss", "hinge"):
        model = SGDClassifier(loss=loss, alpha=0.0001, eta0=0.5,
                              learning_rate="invscaling", n_epochs=30,
                              batch_size=32, random_state=0)
        model.fit(x_train, y_train)
        preds = model.predict(x_test)
        acc = float(np.mean(preds == y_test))
        print(f"Loss: {loss}")
        print(f"  Train size: {len(y_train)}, test size: {len(y_test)}")
        print(f"  Final training loss: {model.loss_:.4f}")
        print(f"  Test accuracy: {acc:.3f}")
        if loss == "log_loss":
            proba = model.predict_proba(x_test)
            print(f"  Mean P(class 1) on test: {np.mean(proba[:, 1]):.3f}")
        print(f"  Weights: {np.round(model.coef_, 3).tolist()}, "
              f"intercept: {model.intercept_:.3f}")
        print(f"  First 5 predictions: {preds[:5].tolist()}")
        print(f"  First 5 true labels: {y_test[:5].tolist()}")

    # Online learning: partial_fit one small batch at a time.
    online = SGDClassifier(loss="log_loss", eta0=0.5, n_epochs=1,
                           batch_size=32, random_state=0)
    online.partial_fit(x_train[:32], y_train[:32], classes=np.array([0, 1]))
    for start in range(32, len(y_train), 32):
        online.partial_fit(x_train[start:start + 32], y_train[start:start + 32])
    online_acc = float(np.mean(online.predict(x_test) == y_test))
    print(f"Online (partial_fit) test accuracy: {online_acc:.3f}")


if __name__ == "__main__":
    main()

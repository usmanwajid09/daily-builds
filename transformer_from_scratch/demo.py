"""Demo: tiny transformer classifies synthetic sequences by bump position.

Class 0 has a bump at time step 2, class 1 at time step seq_len - 3.
Chance accuracy is 50%; a trained transformer should reach ~100%.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from transformer_from_scratch.model import (
    TransformerClassifier,
    make_classification_data,
)


def main():
    X_train, y_train = make_classification_data(n=400, seed=0)
    X_test, y_test = make_classification_data(n=128, seed=99)
    print(f"Train: {X_train.shape}, test: {X_test.shape} "
          f"(bump position is the class signal; chance = 50%)")

    net = TransformerClassifier(input_dim=4, d_model=16, n_heads=2,
                                d_ff=32, n_layers=2, n_classes=2,
                                seq_len=8, seed=0)
    losses = net.fit(X_train, y_train, epochs=80, batch_size=32, lr=0.01)
    print(f"Training loss: first epoch {losses[0]:.4f}, "
          f"final epoch {losses[-1]:.4f}")
    print(f"Train accuracy: {net.accuracy(X_train, y_train):.3f}")
    print(f"Test accuracy:  {net.accuracy(X_test, y_test):.3f}")

    logits, _ = net.forward(X_test[:4])
    print("First 4 test sequences (true label -> predicted -> logits):")
    for i in range(4):
        print(f"  true={y_test[i]}  pred={int(np.argmax(logits[i]))}  "
              f"logits=[{logits[i, 0]:+.2f}, {logits[i, 1]:+.2f}]")


if __name__ == "__main__":
    main()

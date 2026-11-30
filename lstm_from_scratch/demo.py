"""Demo: LSTM from scratch predicts the next step of a sine wave.

Baselines: predicting the mean (0) and persistence (repeat the last
value). A trained LSTM must beat both by a wide margin.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from lstm_from_scratch.model import (
    LSTM,
    make_sine_dataset,
    mean_mse,
    persistence_mse,
)


def main():
    X_train, y_train = make_sine_dataset(n=512, seq_len=10, step=0.3, seed=0)
    X_test, y_test = make_sine_dataset(n=128, seq_len=10, step=0.3, seed=99)
    print(f"Train: {X_train.shape}, test: {X_test.shape} "
          f"(input = 10 sine values, target = next value)")

    print(f"Mean-predictor baseline MSE: {mean_mse(y_test):.6f}")
    print(f"Persistence baseline MSE:   {persistence_mse(X_test, y_test):.6f}")

    net = LSTM(input_size=1, hidden_size=32, output_size=1, seed=0)
    losses = net.fit(X_train, y_train, epochs=150, batch_size=64, lr=0.01)
    print(f"Training loss: first epoch {losses[0]:.6f}, "
          f"final epoch {losses[-1]:.6f}")
    print(f"LSTM test MSE: {net.mse(X_test, y_test):.6f}")
    print(f"LSTM beats persistence by "
          f"{persistence_mse(X_test, y_test) / net.mse(X_test, y_test):.1f}x")

    sample = X_test[:3]
    preds = net.predict(sample).ravel()
    print("First 3 test windows (last value -> true next -> predicted):")
    for i in range(3):
        print(f"  last={sample[i, -1, 0]:+.4f}  "
              f"true={y_test[i, 0]:+.4f}  pred={preds[i]:+.4f}")


if __name__ == "__main__":
    main()

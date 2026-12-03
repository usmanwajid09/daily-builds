"""Demo: GRU from scratch learns sine-wave next-step prediction."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gru_from_scratch.model import (GRURegressor, make_sine_data,
                                    persistence_mse, mean_squared_error)


def main():
    seq_len = 20
    X_train, y_train = make_sine_data(300, seq_len, seed=0)
    X_test, y_test = make_sine_data(100, seq_len, seed=1)

    model = GRURegressor(input_size=1, hidden_size=16, learning_rate=0.01,
                         epochs=300, seed=42)
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)
    persist_mse = persistence_mse(X_test, y_test)

    print("GRU from scratch — sine-wave next-step prediction")
    print("windows: %d train / %d test, seq_len=%d, hidden=%d, epochs=%d"
          % (len(X_train), len(X_test), seq_len, model.hidden_size,
             model.epochs))
    print("initial train loss: %.6f" % model.history_[0])
    print("final train loss:   %.6f" % model.history_[-1])
    print("train MSE:          %.6f" % train_mse)
    print("test MSE:           %.6f" % test_mse)
    print("persistence baseline MSE (predict last value): %.6f"
          % persist_mse)
    print("test MSE is %.1fx better than the persistence baseline"
          % (persist_mse / test_mse))
    print()
    print("First 5 test windows — predicted vs actual next value:")
    for i in range(5):
        print("  window %d: predicted %+.4f  actual %+.4f  (last seen %+.4f)"
              % (i + 1, test_pred[i], y_test[i], X_test[i, -1, 0]))


if __name__ == "__main__":
    main()

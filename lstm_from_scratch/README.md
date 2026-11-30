# lstm_from_scratch

An LSTM built from scratch with numpy only — no torch, no TensorFlow.
It implements the full LSTM cell (forget / input / candidate / output
gates) with backpropagation through time and Adam optimisation with
gradient clipping. The forget-gate bias starts at 1 so the cell remembers
by default.

- `LSTM(input_size, hidden_size, output_size)` — `forward()`, `predict()`,
  `loss_and_grads()` (full BPTT), `fit()` (minibatch Adam), `mse()`.
- `make_sine_dataset()` — random sine-wave windows; the task is to predict
  the next value after a 10-step window.
- `persistence_mse()` / `mean_mse()` — the two baselines the trained model
  must beat.

## Run

```bash
python lstm_from_scratch/demo.py
```

## Demo output

Trains 150 epochs (hidden size 32) on 512 sine windows, evaluated on 128
held-out windows:

```text
Train: (512, 10, 1), test: (128, 10, 1) (input = 10 sine values, target = next value)
Mean-predictor baseline MSE: 0.518560
Persistence baseline MSE:   0.043231
Training loss: first epoch 0.237118, final epoch 0.000075
LSTM test MSE: 0.000047
LSTM beats persistence by 913.7x
First 3 test windows (last value -> true next -> predicted):
  last=-0.3928  true=-0.1035  pred=-0.1096
  last=-0.0326  true=+0.2642  pred=+0.2553
  last=-0.3586  true=-0.0667  pred=-0.0731
```

The LSTM is ~900x better than repeating the last value and ~10,000x
better than predicting the mean — it genuinely learned the sine dynamics,
not chance-level guessing.

## Tests

```bash
python -m pytest tests/test_lstm_from_scratch.py -v
```

The test suite includes a numerical gradient check of the BPTT
implementation (worst relative error ~6e-06, i.e. floating-point noise).

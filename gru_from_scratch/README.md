# GRU From Scratch

A **Gated Recurrent Unit** (GRU) implemented by hand in numpy — no
deep-learning framework, no sklearn, no scipy. The GRU reads a window
of 20 sine-wave samples and predicts the next value, learning the
oscillation from data alone.

## How it works

Each time step runs the GRU cell:

- **Update gate** `z = sigmoid(x @ Wz + h @ Uz + bz)` — how much of the
  new candidate state to keep.
- **Reset gate** `r = sigmoid(x @ Wr + h @ Ur + br)` — how much of the
  past hidden state the candidate may see.
- **Candidate** `h~ = tanh(x @ Wh + (r * h) @ Uh + bh)`
- **New hidden state** `h = (1 - z) * h + z * h~`

The prediction is a linear read-out from the final hidden state,
`y = h_last @ Wy + by`, trained with mean squared error. Gradients
are computed by **backpropagation through time** (hand-derived for
every gate, verified against numerical gradients in the tests) and
applied with the **Adam** optimizer (per-parameter gradient clipping
at ±5 keeps training stable). Weights use Xavier-style init so gates
start half-open.

Data: `make_sine_data()` builds windows of `sin(freq * t + phase)`
with random phase and frequency in [0.8, 1.2], sampled every 0.1 —
the task is next-step prediction.

## How to run

```bash
python gru_from_scratch/demo.py
```

## Example output

```
GRU from scratch — sine-wave next-step prediction
windows: 300 train / 100 test, seq_len=20, hidden=16, epochs=300
initial train loss: 2.142783
final train loss:   0.000185
train MSE:          0.000184
test MSE:           0.000189
persistence baseline MSE (predict last value): 0.005284
test MSE is 28.0x better than the persistence baseline

First 5 test windows — predicted vs actual next value:
  window 1: predicted -0.8295  actual -0.8100  (last seen -0.8676)
  window 2: predicted +0.9905  actual +0.9980  (last seen +0.9994)
  window 3: predicted -0.0619  actual -0.0580  (last seen +0.0566)
  window 4: predicted +0.9849  actual +0.9776  (last seen +0.9943)
  window 5: predicted -0.8771  actual -0.8752  (last seen -0.8155)
```

The model genuinely learns the wave: test MSE 0.000189 is 28× better
than the naive persistence baseline (just repeating the last value),
which is the best a model that learned nothing could do.

## Tests

```bash
python -m pytest tests/test_gru_from_scratch.py
```

13 tests, all passing — forward shapes, training reduces loss,
prediction beats the persistence baseline, a central-difference
gradient check of the full BPTT, input-validation errors, unfitted
`predict` raising, and determinism with a fixed seed.

# transformer_from_scratch

A tiny transformer **encoder** built from scratch with numpy only — no
deep-learning framework. It classifies short sequences whose class is
encoded by the *position* of a bump in the signal, so the model must use
order (positional encoding + attention) to solve it.

## What it does

- **Scaled dot-product attention** (`scaled_dot_product_attention`):
  `softmax(QKᵀ/√d_k)V`, with weights that sum to 1 per query.
- **Multi-head self-attention**: learned Q/K/V/O projections, heads split
  and re-merged, with a full analytic backward pass.
- **Sinusoidal positional encoding** (`positional_encoding`): sine on even
  dims, cosine on odd dims, wavelengths from 2π to 2π·10000.
- **Encoder block**: attention → residual → layer norm → feed-forward
  (ReLU) → residual → layer norm, stacked `n_layers` times.
- **Classifier**: learned input projection + positional encoding, mean
  pooling over time, linear head, softmax cross-entropy loss.
- **Training**: Adam optimiser, mini-batch gradient descent, with analytic
  gradients checked against numerical gradients in the tests.

## How to run

```bash
python transformer_from_scratch/demo.py
python -m pytest tests/test_transformer_from_scratch.py -v
```

## Example output

```
Train: (400, 8, 4), test: (128, 8, 4) (bump position is the class signal; chance = 50%)
Training loss: first epoch 0.7258, final epoch 0.0000
Train accuracy: 1.000
Test accuracy:  0.930
First 4 test sequences (true label -> predicted -> logits):
  true=0  pred=0  logits=[+3.41, -3.52]
  ...
```

## Notes

- Inputs must be `(batch, seq_len, input_dim)` with the fixed `seq_len`
  given at construction; anything else raises `ValueError`.
- `d_model` must be even and divisible by `n_heads`.

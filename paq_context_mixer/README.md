# paq_context_mixer

PAQ-style bit prediction: order-0, order-1 and order-2 context
models (context = partial current byte plus previous whole bytes)
each predict P(next bit = 1) from 0/1 counts in that context. The
predictions are stretched through log(p/(1-p)), combined with
learned weights, and squashed back through a sigmoid; weights move
online by gradient descent on the log loss after every bit, so the
mixer leans on whichever order is predicting well right now.

Average log loss is the ideal coded size, so `process` and
`evaluate` report bits/byte directly comparable with an order-0
predictor. Predictions are always strictly inside (0, 1).
Standard library only.

## Usage

```python
from paq_context_mixer.paq_context_mixer import ContextMixer, evaluate

mixer = ContextMixer()
p = mixer.predict_bit()   # P(next bit = 1)
mixer.update(1)
stats = mixer.process(b"some text ...")
result = evaluate(b"the quick brown fox ... " * 40)
result["mixer_bits_per_byte"] < result["order0_bits_per_byte"]
```

Invalid learning rates, orders, bits, or empty data raise
`ValueError`; non-numeric inputs raise `TypeError`.

## Demo

```bash
python paq_context_mixer/demo.py
```

## Tests

```bash
python -m pytest tests/test_paq_context_mixer.py -q
```

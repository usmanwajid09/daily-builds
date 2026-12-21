"""PAQ-style context mixing bit prediction.

PAQ compressors predict the next *bit* with several context models
and combine their predictions with a neural-network-style mixer.
Each model here is an order-0/1/2 context model: the context is the
partially decoded current byte (bits so far, with a leading 1 marker
as in PAQ) plus, for higher orders, the previous one or two whole
bytes.  A model stores counts of 0s and 1s seen in its context and
predicts P(bit=1) from them.

Mixing happens in the logistic domain: each model's probability is
stretched through log(p/(1-p)), the stretched values are combined
with learned weights, and a sigmoid squashes the sum back to a
probability.  After each bit the weights move online by gradient
descent on the log loss, so models that are predicting well in the
current kind of data gain influence.  The average log loss is the
ideal coded size: bits/byte = total -log2 P(actual bit) / n_bytes,
which is what an arithmetic coder driven by this predictor would
achieve.  Standard library only.
"""

from __future__ import annotations

import math

_EPS = 1e-9
_MAX_COUNT = 256  # halve a context's counts past this, to stay adaptive


def _check_bytes(data, name="data"):
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    if not isinstance(data, bytes):
        raise TypeError(f"{name} must be bytes, got {type(data).__name__}")
    return data


def stretch(p):
    """Logistic stretch: log(p / (1 - p)), with p clipped away from 0/1."""
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise TypeError("p must be a number")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    p = min(max(float(p), _EPS), 1.0 - _EPS)
    return math.log(p / (1.0 - p))


def squash(x):
    """Inverse of :func:`stretch`: the logistic sigmoid."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError("x must be a number")
    if x >= 0:
        result = 1.0 / (1.0 + math.exp(-x))
    else:
        exp_x = math.exp(x)
        result = exp_x / (1.0 + exp_x)
    # Clip so extreme inputs still land strictly inside (0, 1).
    return min(max(result, _EPS), 1.0 - _EPS)


class _ContextModel:
    """Counts of 0/1 bits per context key."""

    def __init__(self):
        self.counts = {}

    def predict(self, context):
        zeros, ones = self.counts.get(context, (0, 0))
        return (ones + 0.5) / (zeros + ones + 1.0)

    def update(self, context, bit):
        zeros, ones = self.counts.get(context, (0, 0))
        if bit:
            ones += 1
        else:
            zeros += 1
        if zeros + ones > _MAX_COUNT:
            zeros = (zeros + 1) // 2
            ones = (ones + 1) // 2
        self.counts[context] = (zeros, ones)


class ContextMixer:
    """Mix order-0, order-1 and order-2 bit predictions PAQ-style.

    ``learning_rate`` scales the online weight update.  Feed bits
    with :meth:`predict_bit` then :meth:`update`, or whole bytes
    with :meth:`process`.
    """

    ORDERS = (0, 1, 2)

    def __init__(self, learning_rate=0.02, orders=ORDERS):
        if isinstance(learning_rate, bool) or \
                not isinstance(learning_rate, (int, float)):
            raise TypeError("learning_rate must be a number")
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError(
                f"learning_rate must be in (0, 1], got {learning_rate}")
        orders = tuple(orders)
        if not orders or any(
                isinstance(o, bool) or not isinstance(o, int) or o < 0
                for o in orders):
            raise ValueError(
                f"orders must be non-negative ints, got {orders!r}")
        if len(set(orders)) != len(orders):
            raise ValueError(f"orders must be unique, got {orders!r}")
        self.learning_rate = float(learning_rate)
        self.orders = orders
        self.reset()

    def reset(self):
        """Forget all learned counts and weights."""
        self._models = [_ContextModel() for _ in self.orders]
        self.weights = [1.0] * len(self.orders)
        self._partial = 1          # current byte bits with leading 1
        self._history = []         # completed bytes, most recent last
        self._pending = None       # (contexts, stretched, prediction)
        self.bits_seen = 0
        self.total_log_loss = 0.0  # in bits
        return self

    def _contexts(self):
        contexts = []
        for order in self.orders:
            previous = tuple(
                self._history[-i - 1] if i < len(self._history) else 0
                for i in range(order))
            contexts.append((previous, self._partial))
        return contexts

    def model_predictions(self):
        """Each model's individual P(next bit = 1), in orders order."""
        return [model.predict(ctx)
                for model, ctx in zip(self._models, self._contexts())]

    def predict_bit(self):
        """Predict P(next bit = 1); always strictly inside (0, 1)."""
        contexts = self._contexts()
        stretched = [stretch(model.predict(ctx))
                     for model, ctx in zip(self._models, contexts)]
        combined = sum(w * s for w, s in zip(self.weights, stretched))
        prediction = min(max(squash(combined), _EPS), 1.0 - _EPS)
        self._pending = (contexts, stretched, prediction)
        return prediction

    def update(self, bit):
        """Learn from the actual next bit (0 or 1)."""
        if isinstance(bit, bool) or not isinstance(bit, int):
            raise TypeError(f"bit must be int 0 or 1, got {bit!r}")
        if bit not in (0, 1):
            raise ValueError(f"bit must be 0 or 1, got {bit}")
        if self._pending is None:
            self.predict_bit()
        contexts, stretched, prediction = self._pending
        self._pending = None
        probability = prediction if bit else 1.0 - prediction
        self.total_log_loss += -math.log2(probability)
        self.bits_seen += 1
        error = bit - prediction
        for i in range(len(self.weights)):
            self.weights[i] += self.learning_rate * error * stretched[i]
        for model, ctx in zip(self._models, contexts):
            model.update(ctx, bit)
        self._partial = (self._partial << 1) | bit
        if self._partial >= 256:
            self._history.append(self._partial & 0xFF)
            if len(self._history) > max(self.orders, default=0):
                self._history = self._history[-max(self.orders):] \
                    if max(self.orders) else []
            self._partial = 1
        return self

    def process(self, data):
        """Feed whole bytes (MSB first); return a stats dict."""
        data = _check_bytes(data)
        if not data:
            raise ValueError("data must be non-empty")
        start_loss = self.total_log_loss
        for byte in data:
            for shift in range(7, -1, -1):
                self.predict_bit()
                self.update((byte >> shift) & 1)
        bits = self.total_log_loss - start_loss
        return {
            "bytes": len(data),
            "bits": bits,
            "bits_per_byte": bits / len(data),
            "weights": list(self.weights),
        }


def evaluate(data, learning_rate=0.02):
    """Compare the full mixer against an order-0-only predictor.

    Returns a dict with bits/byte for both and the saving.  Both
    predictors start fresh and learn online over the same data.
    """
    data = _check_bytes(data)
    if not data:
        raise ValueError("data must be non-empty")
    mixer = ContextMixer(learning_rate=learning_rate).process(data)
    order0 = ContextMixer(learning_rate=learning_rate,
                          orders=(0,)).process(data)
    return {
        "bytes": len(data),
        "mixer_bits_per_byte": mixer["bits_per_byte"],
        "order0_bits_per_byte": order0["bits_per_byte"],
        "saving_bits_per_byte":
            order0["bits_per_byte"] - mixer["bits_per_byte"],
        "weights": mixer["weights"],
    }

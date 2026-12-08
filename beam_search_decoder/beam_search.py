"""Beam search decoding over a step-probability function.

The caller supplies ``step_fn(prefix) -> {token: log_probability}``
giving the next-token log-probabilities for a prefix tuple (which
starts as ``(start_token,)``). Beam search keeps the ``beam_width``
best live hypotheses, collects hypotheses that emit ``end_token``,
and ranks finished results by ``score / length ** length_penalty``
(length counts generated tokens including the end token).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Hypothesis:
    """A decoded sequence: generated tokens, total log-prob, finished."""

    tokens: tuple
    score: float
    finished: bool = False

    def normalized_score(self, length_penalty=0.0):
        if not isinstance(length_penalty, (int, float)) or isinstance(length_penalty, bool) \
                or length_penalty < 0:
            raise ValueError("length_penalty must be a number >= 0")
        length = max(len(self.tokens), 1)
        return self.score / (length ** length_penalty)


def _validate_step_output(output):
    if not hasattr(output, "items"):
        raise TypeError("step_fn must return a mapping of token to log-probability")
    items = list(output.items())
    if not items:
        raise ValueError("step_fn returned no candidate tokens")
    for token, log_prob in items:
        if not isinstance(token, str) or not token:
            raise ValueError("candidate tokens must be non-empty strings")
        if not isinstance(log_prob, (int, float)) or isinstance(log_prob, bool) \
                or not math.isfinite(log_prob) or log_prob > 1e-9:
            raise ValueError("log-probabilities must be finite numbers <= 0")
    return items


def beam_search(step_fn, start_token="<s>", end_token="</s>", beam_width=3,
                max_length=10, length_penalty=0.0):
    """Decode with beam search; return hypotheses best first.

    Finished hypotheses (ended with ``end_token``) are returned when
    any exist; otherwise the best live hypotheses at ``max_length``
    are returned with ``finished=False``.
    """
    if not callable(step_fn):
        raise TypeError("step_fn must be callable")
    for value, name in ((start_token, "start_token"), (end_token, "end_token")):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    if start_token == end_token:
        raise ValueError("start_token and end_token must differ")
    if not isinstance(beam_width, int) or isinstance(beam_width, bool) or beam_width < 1:
        raise ValueError("beam_width must be a positive integer")
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if not isinstance(length_penalty, (int, float)) or isinstance(length_penalty, bool) \
            or length_penalty < 0:
        raise ValueError("length_penalty must be a number >= 0")

    live = [Hypothesis(tokens=(), score=0.0)]
    finished = []
    for _ in range(max_length):
        if not live:
            break
        candidates = []
        for hyp in live:
            prefix = (start_token,) + hyp.tokens
            for token, log_prob in _validate_step_output(step_fn(prefix)):
                new = Hypothesis(tokens=hyp.tokens + (token,),
                                 score=hyp.score + float(log_prob),
                                 finished=(token == end_token))
                (finished if new.finished else candidates).append(new)
        candidates.sort(key=lambda h: (-h.normalized_score(length_penalty), h.tokens))
        live = candidates[:beam_width]
    results = finished if finished else live
    results = sorted(results,
                     key=lambda h: (-h.normalized_score(length_penalty), h.tokens))
    return results[:beam_width] if finished else results


def greedy_decode(step_fn, start_token="<s>", end_token="</s>", max_length=10):
    """Greedy decoding (beam width 1); returns the best Hypothesis."""
    return beam_search(step_fn, start_token, end_token,
                       beam_width=1, max_length=max_length)[0]


def transition_step_fn(table):
    """Build a step function from a first-order transition table.

    ``table`` maps a token to ``{next_token: probability}`` with
    probabilities in ``(0, 1]`` summing to at most 1. Unknown tokens
    raise ``KeyError`` when reached.
    """
    if not hasattr(table, "items") or not table:
        raise ValueError("table must be a non-empty mapping")
    log_table = {}
    for token, row in table.items():
        if not isinstance(token, str) or not token:
            raise ValueError("table keys must be non-empty strings")
        if not hasattr(row, "items") or not row:
            raise ValueError(f"transition row for {token!r} must be a non-empty mapping")
        total = 0.0
        log_row = {}
        for nxt, prob in row.items():
            if not isinstance(nxt, str) or not nxt:
                raise ValueError("next tokens must be non-empty strings")
            if not isinstance(prob, (int, float)) or isinstance(prob, bool) \
                    or not 0.0 < prob <= 1.0:
                raise ValueError("probabilities must satisfy 0 < p <= 1")
            total += prob
            log_row[nxt] = math.log(prob)
        if total > 1.0 + 1e-9:
            raise ValueError(f"probabilities for {token!r} sum to more than 1")
        log_table[token] = log_row

    def step_fn(prefix):
        last = prefix[-1]
        if last not in log_table:
            raise KeyError(f"no transitions defined for token {last!r}")
        return dict(log_table[last])

    return step_fn


# Toy table where greedy picks "a" then "d", but the best full
# sequence is "b c </s>" (0.4 * 0.9 * 0.9 = 0.324, vs greedy's
# "a d c </s>" at 0.6 * 0.6 * 0.8 * 0.9 = 0.259).
TOY_TABLE = {
    "<s>": {"a": 0.6, "b": 0.4},
    "a": {"c": 0.4, "d": 0.6},
    "b": {"c": 0.9, "d": 0.1},
    "c": {"</s>": 0.9, "d": 0.1},
    "d": {"</s>": 0.2, "c": 0.8},
}

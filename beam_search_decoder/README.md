# beam_search_decoder

Beam search decoding over any `step_fn(prefix) -> {token: log_prob}`
function, with optional length penalty
(`score / length ** length_penalty`). Includes a helper that builds a
step function from a first-order transition table of probabilities,
plus greedy decoding as beam width 1.

## Usage

```python
from beam_search_decoder.beam_search import TOY_TABLE, beam_search, transition_step_fn

results = beam_search(transition_step_fn(TOY_TABLE), beam_width=3, max_length=10)
print(results[0].tokens, results[0].score, results[0].finished)
# ('b', 'c', '</s>') ... True  -- beats greedy's ('a', 'd', 'c', '</s>')
```

Invalid beam width / max length / length penalty, non-callable step
functions, empty candidate sets, and positive "log-probabilities"
raise `TypeError`/`ValueError`. If nothing finishes within
`max_length`, the best live hypotheses are returned unfinished.

## Demo

```bash
python beam_search_decoder/demo.py
```

## Tests

```bash
python -m pytest tests/test_beam_search_decoder.py -q
```

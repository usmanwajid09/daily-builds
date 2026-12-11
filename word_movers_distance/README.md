# word_movers_distance

Word Mover's Distance from scratch: a document is a normalised
distribution over its words, and WMD is the minimum cost of
transporting one document's mass onto the other's, where moving
mass between words costs their Euclidean embedding distance.
Documents with no shared words can still be close if their words
are semantically near. Stdlib only — no scipy.

## Usage

```python
from word_movers_distance.word_movers_distance import word_movers_distance

embeddings = {"king": [2, 1], "queen": [2, -1], "man": [0, 1], "woman": [0, -1]}
word_movers_distance("king man", "queen woman", embeddings)   # 2.0
word_movers_distance("king", "king", embeddings)              # 0.0
```

The default `method="exact"` solves the transport problem exactly
with a min-cost-flow solver (successive shortest augmenting paths)
written in this module. `method="greedy"` allocates cheapest pairs
first — faster, but only an upper bound on the true distance.
Also: `wmd_matrix` (pairwise) and `nearest_document`.

Words missing from `embeddings` raise `ValueError` by default;
pass `oov="skip"` to drop and renormalise. Mismatched embedding
dimensions and non-finite values are rejected.

## Demo

```bash
python word_movers_distance/demo.py
```

## Tests

```bash
python -m pytest tests/test_word_movers_distance.py -q
```

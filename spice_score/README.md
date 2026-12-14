# spice_score

A simplified SPICE metric for image captions. SPICE parses a caption into
semantic tuples — objects, attributes, and relations — and scores the F1
overlap with the tuples from the reference captions, so word order and
phrasing matter less than *what is described*.

## How it works

`parse_tuples` uses small lexicons (nouns, adjectives, prepositions, verbs)
plus positional rules:

- every noun → `("object", noun)`
- adjective before a noun, or after a copula → `("attribute", noun, adjective)`
- preposition between two nouns → `("relation", noun, prep, noun)`

Words outside every lexicon that are not stopwords/verbs are treated as
candidate objects, so unseen nouns still count. `spice_score` computes
precision/recall/F1 of the candidate tuples against the union of the
reference tuples; `corpus_spice` averages over a corpus.

## Usage

```python
from spice_score.spice_score import parse_tuples, spice_score, corpus_spice

parse_tuples("a red cat on a mat")
# {('object', 'cat'), ('object', 'mat'),
#  ('attribute', 'cat', 'red'), ('relation', 'cat', 'on', 'mat')}

spice_score("a cat on a mat", ["a red cat on a mat"])  # 0.857...
corpus_spice(["a cat on a mat"], [["a red cat on a mat"]])
```

## Run

```bash
python spice_score/demo.py
python -m pytest tests/test_spice_score.py -q
```

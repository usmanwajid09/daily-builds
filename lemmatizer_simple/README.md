# lemmatizer_simple

A rule-based English lemmatizer, implemented from scratch using only
the standard library. It reduces inflected words to their dictionary
form — `children` -> `child`, `running` -> `run`, `studies` ->
`study` — for use in search, text normalisation and NLP pipelines
where stemming would be too aggressive.

## How it works

Rules are applied in order:

1. **Irregular forms dictionary** — `children`/`men`/`feet`/`went`/
   `better` and other irregular plurals, verbs and comparatives.
2. **Silent-`e` exceptions** — `making` -> `make`, `liked` -> `like`
   (forms a pure suffix rule cannot recover).
3. **Suffix rules** — `-ies` -> `-y` (`stories` -> `story`),
   `-ing`/`-ed` with doubled-consonant handling (`running` -> `run`,
   `stopped` -> `stop`) and `-ied` -> `-y` (`studied` -> `study`),
   `-es` after `ch`/`sh`/`ss`/`x`/`z`/`o` (`watches` -> `watch`,
   `goes` -> `go`), plain `-s` (`dogs` -> `dog`).
4. **Do-not-strip list** — `bus`, `this`, `series`, `status` and
   similar words that merely end in `s` are left alone.

`lemmatize_sentence()` lemmatizes every word while keeping
punctuation and spacing. Output is lower-cased.

## Usage

```python
from lemmatizer_simple.lemmatizer import lemmatize, lemmatize_sentence

lemmatize("children")   # 'child'
lemmatize("running")    # 'run'
lemmatize("studies")    # 'study'
lemmatize("bus")        # 'bus'  (left alone)
lemmatize_sentence("The children were running.")
# 'the child be run.'
```

Non-string input raises `TypeError`; empty or non-letter input raises
`ValueError`.

## Demo

```bash
python lemmatizer_simple/demo.py
```

Example output:

```
Word lemmas:
  children   -> child
  running    -> run
  studies    -> study
  watches    -> watch
  boxes      -> box
  went       -> go
  better     -> good
  making     -> make
  stopped    -> stop
  tried      -> try
  dogs       -> dog
  bus        -> bus
  series     -> series

Sentence: The children were running and studying while the dogs watched.
Lemmatized: the child be run and study while the dog watch.
```

## Tests

```bash
python -m pytest tests/test_lemmatizer_simple.py -v
```

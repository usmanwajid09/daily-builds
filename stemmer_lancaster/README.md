# stemmer_lancaster

A Lancaster stemmer (Paice, 1990) implemented from scratch in pure
Python (standard library only). Where the Porter stemmer runs five
careful steps, Lancaster runs one long ordered list of
suffix-stripping rules, each of which may delete a suffix, replace it,
or protect the ending. Some rules only fire while the word is still
"intact" (no rule has changed it yet), and after a rule fires the scan
restarts from the top of the list, so a suffix exposed by one rule can
be stripped by an earlier rule. A rule never strips a word down to a
stem with no vowel, or to fewer than two letters.

The result is shorter, more aggressive stems than Porter produces --
`living` and `lively` both become `liv`, `maximum` becomes `maxim`,
`relational` becomes `relat`, `generalization` becomes `gener`.

## Usage

```python
from stemmer_lancaster import stem, stem_text, LancasterStemmer

stem("running")        # "run"
stem("relational")     # "relat"
stem("connections")    # "connect"
stem_text("The living dogs are running!")
# "the liv dog ar run!"

stemmer = LancasterStemmer()
stemmer.stem("presumably")  # "presum"
```

Input validation: an empty word raises `ValueError`, a non-string
raises `TypeError`, and a word containing non-letters raises
`ValueError`.

## How to run

```bash
python stemmer_lancaster/demo.py
python -m pytest tests/test_stemmer_lancaster.py
```

## Example output

```
Lancaster stemmer demo (aggressive, Paice 1990)
=======================================================

Word -> stem:
  caresses         -> caress
  ponies           -> poni
  running          -> run
  hopping          -> hop
  living           -> liv
  lively           -> liv
  relational       -> relat
  maximum          -> maxim
  presumably       -> presum
  provision        -> provid
  generalization   -> gener
  happiness        -> happi
  connected        -> connect
  connecting       -> connect
  connection       -> connect

Sentence: 'The living connections are maximizing happiness presumably'
Stemmed:  'the liv connect ar maximiz happi presum'
Distinct raw words: 7 -> distinct stems: 7
```

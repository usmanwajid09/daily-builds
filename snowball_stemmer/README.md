# snowball_stemmer

English Snowball (Porter2) stemmer: R1/R2 regions (with the
`gener`/`commun`/`arsen` special cases), exception and invariant
word lists, steps 0-5, valid li-endings, double-consonant and
short-syllable handling. Stdlib only.

## Usage

```python
from snowball_stemmer.snowball import stem, stem_text

stem("relational")   # 'relat'
stem("ponies")       # 'poni'
stem_text("The cats were running")  # 'the cat were run'
```

Non-string input raises `TypeError`; empty or non-letter words
raise `ValueError`. Words of length <= 2 are returned unchanged.

## Demo

```bash
python snowball_stemmer/demo.py
```

Stems 24 sample words (e.g. `caresses -> caress`,
`vietnamization -> vietnam`, `controll -> control`) plus a sentence.

## Tests

```bash
python -m pytest tests/test_snowball_stemmer.py -q
```

Covers the canonical Snowball example vocabulary for each step,
exceptions, invariants, and input validation.

# Lesk Word-Sense Disambiguation

Word-sense disambiguation (WSD) from scratch using the classic **Lesk
algorithm**, standard library only — no NLTK, no word embeddings.

## What it does

Given an ambiguous word and a sentence (context), it picks the sense whose
dictionary definition best matches the context.

- **Simplified Lesk**: for each sense, count how many words the context
  shares with the sense's gloss (definition) and example sentences.
- **Extended Lesk**: same overlap, but each sense also scores words from
  its *related* senses' glosses and examples (e.g. the financial sense of
  "bank" is related to the storage sense).

Built-in dictionary covers 5 ambiguous words — `bank` (3 senses), `bat`
(2), `light` (3), `plant` (2), `crane` (2) — each with a gloss, example
sentences, and related-sense links. Stopwords are removed and matching is
case-insensitive; the target word itself never counts toward the overlap.

## API

```python
from lesk_wsd.lesk import disambiguate, rank_senses

disambiguate("bank", "She deposited her savings at the bank.")
# {'sense_id': 'bank#1',
#  'gloss': 'a financial institution that accepts deposits and lends money',
#  'score': 1, 'overlap_words': ['savings'], 'method': 'simplified'}

rank_senses("bat", "A bat flew out of the cave at night.", method="extended")
# [{'sense_id': 'bat#2', 'gloss': '...', 'score': 4, ...}, ...]  best first
```

`disambiguate(word, context, method="simplified")` accepts
`method="simplified"` or `"extended"`. Ties are broken by dictionary order
(the first listed sense wins).

Input validation: `TypeError` for non-string word/context/method,
`ValueError` for empty word/context, unknown words, or unknown methods.

## How to run

```bash
cd ~/workspace/daily-builds
~/workspace/db-venv/bin/python -m lesk_wsd.demo
~/workspace/db-venv/bin/python -m pytest tests/test_lesk_wsd.py -v
```

(`demo.py` also runs standalone from any directory:
`python lesk_wsd/demo.py`.)

## Example output

```
Word: 'bank'
Context: She deposited her savings and applied for a loan at the bank.
  [simplified] -> bank#1 (score 1)
      gloss: a financial institution that accepts deposits and lends money
      overlap words: savings
      all scores: bank#1=1, bank#2=0, bank#3=0
  [extended] -> bank#1 (score 2)
      ...

Word: 'bat'
Context: A bat flew out of the dark cave at night hunting insects.
  [simplified] -> bat#2 (score 6)
      gloss: a nocturnal flying mammal with leathery wings
      overlap words: cave, dark, flew, insects, night, out
      all scores: bat#2=6, bat#1=0
```

## Files

- `lesk.py` — sense dictionary, tokeniser, simplified/extended Lesk,
  `disambiguate` / `rank_senses`
- `demo.py` — compares both methods on 11 example sentences
- `__init__.py` — re-exports the public API
- `../tests/test_lesk_wsd.py` — 21 pytest tests

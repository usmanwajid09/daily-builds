# phoneme_counter

Heuristic grapheme-to-phoneme (G2P) mapping for English spelling to
ARPAbet-style phoneme symbols, plus phoneme frequency counting and
word comparison. Standard library only.

## How it works

Ordered rules, longest grapheme first:

- **Digraphs/trigraphs**: `tch -> CH`, `dge -> JH`, `igh -> AY`,
  `sh -> SH`, `ch -> CH`, `th -> TH`, `ph -> F`, `wh -> W`,
  `ck -> K`, `ng -> NG`, `qu -> K W`, silent `gh`, vowel teams
  (`ee/ea -> IY`, `oo -> UW`, `ou/ow -> AW`, `oi/oy -> OY`,
  `ai/ay -> EY`, `oa -> OW`), r-coloured vowels (`er/ir/ur -> ER`,
  `ar -> AA R`, `or -> AO R`).
- **Single letters with context**: soft `c`/`g` before e/i/y
  (`city -> S IH T IY`), `x -> K S`, initial `y -> Y` vs final
  `y -> IY`, and silent final `e` (`make -> M AE K`).

`analyze_word` adds vowel/consonant phoneme split and a syllable
estimate (vowel-phoneme count); `analyze_text` aggregates frequency;
`compare_words` reports shared/unique phonemes and Jaccard similarity.

## Usage

```python
from phoneme_counter.phoneme_counter import (
    grapheme_to_phonemes, count_phonemes, compare_words)

grapheme_to_phonemes("ship")    # ['SH', 'IH', 'P']
grapheme_to_phonemes("phone")   # ['F', 'AA', 'N']
count_phonemes("the cat")       # {'TH': 1, 'EH': 1, 'K': 1, 'AE': 1, 'T': 1}
compare_words("ship", "chip")   # shared ['IH', 'P'], jaccard 0.5
```

Empty/non-letter words and word-less text raise `ValueError`.

## Demo

```bash
python -m phoneme_counter.demo
```

Example output:

```
ship    -> SH IH P
phone   -> F AA N
cheese  -> CH IY S
night   -> N AY T
queen   -> K W IY N
city    -> S IH T IY
box     -> B AA K S

ship vs chip: shared ['IH', 'P'], jaccard 0.50
Text: 9 words, 31 phonemes, most common ('K', 3), top 5 [('K', 3), ('AA', 3), ('TH', 2), ('EH', 2), ('S', 2)]
```

## Limitations

A spelling heuristic, not a pronouncing dictionary: voiced `th`
(*the* = DH) is not distinguished, `gh` is always silent (wrong for
*cough*), vowel length from silent `e` is not modelled (*make* gets
AE, not EY), homographs (*read*) get one reading, and stress is not
marked. Good for frequency stats and rough comparisons, not TTS.

## Tests

```bash
python -m pytest tests/test_phoneme_counter.py -q
```

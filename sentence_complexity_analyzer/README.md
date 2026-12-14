# sentence_complexity_analyzer

Scores sentence complexity from transparent ingredients: length, clause
markers, and passive voice — plus a document summary with length
statistics and a Flesch reading-ease estimate.

## How it works

- **Clause markers**: subordinators (`because`, `although`, `while`, ...)
  and relative pronouns (`which`, `who`, `that`) introducing extra clauses.
- **Passive voice**: a be-verb (`is`, `was`, `were`, ...) followed by an
  optional adverb and a past participle (`-ed`/`-en` ending or an irregular
  such as `written`).
- **Score** (0–100): `2·words + 12·clause_markers + 8·passive
  + 5·max(0, mean_word_length − 4)`, capped at 100.
  Levels: <25 simple, <50 moderate, <75 complex, else very complex.
- **Flesch reading ease** uses a vowel-group syllable counter.

## Usage

```python
from sentence_complexity_analyzer.sentence_complexity_analyzer import (
    analyze_sentence, analyze_text)

analyze_sentence("The report was written because the data changed.")
# {'word_count': 8, 'clause_marker_count': 1, 'passive_count': 1,
#  'is_passive': True, 'complexity_score': ..., 'level': 'moderate', ...}

analyze_text("The cat sat. She smiled because the sun was warm.")
# per-sentence list + mean/median/std length, passive ratio, Flesch, ...
```

## Run

```bash
python sentence_complexity_analyzer/demo.py
python -m pytest tests/test_sentence_complexity_analyzer.py -q
```

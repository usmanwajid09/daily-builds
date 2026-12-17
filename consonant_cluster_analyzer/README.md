# consonant_cluster_analyzer

Finds consonant clusters (runs of 2+ consonant letters) in words and
text, using only the standard library: onset/medial/coda positions,
maximum cluster length, cluster frequency, and a rough
pronounceability score.

## How it works

- `find_clusters(word)` returns each cluster with offsets and position
  (`onset` = word-initial, `coda` = word-final, else `medial`).
- `analyze_word(word)` adds vowel/consonant counts, onset/coda
  clusters, consonant ratio and pronounceability.
- `cluster_frequency(text)` / `analyze_text(text)` aggregate over a
  text: totals, most common cluster, average cluster length, hardest
  word.
- **Pronounceability** (heuristic, 0-1): starts at 1, loses 0.12 per
  consonant beyond two in each cluster, 0.25 for a vowel-less word,
  plus a small penalty for a consonant:vowel ratio above 2.

## Usage

```python
from consonant_cluster_analyzer.consonant_cluster_analyzer import (
    find_clusters, analyze_word, analyze_text)

find_clusters("street")   # [{'cluster': 'str', 'position': 'onset', ...}]
analyze_word("strengths") # max_cluster_length 5 ('ngths' coda)
analyze_text("the strong students struggle")
```

Empty/non-letter words, word-less text, and `min_length < 1` raise
`ValueError`.

## Demo

```bash
python -m consonant_cluster_analyzer.demo
```

Example output:

```
banana     clusters: none                         max=1 pronounceability=1.00
street     clusters: str(onset)                   max=3 pronounceability=0.88
splash     clusters: spl(onset), sh(coda)         max=3 pronounceability=0.73
strengths  clusters: str(onset), ngths(coda)       max=5 pronounceability=0.22
rhythm     clusters: rhythm(onset)                max=6 pronounceability=0.27
twelfths   clusters: tw(onset), lfths(coda)       max=5 pronounceability=0.39

Text: 11 words, 16 clusters, most common ('str', 4), max cluster length 5, hardest word 'strengths' (0.22)
```

## Limitations

Spelling, not sound: `y` counts as a consonant (so `rhythm` has no
vowel), digraphs like `sh`/`th` count as two letters though they are
one sound, and silent letters (`knight`) are not special-cased. The
pronounceability score is a made-up heuristic for ranking words, not
a phonological model.

## Tests

```bash
python -m pytest tests/test_consonant_cluster_analyzer.py -q
```

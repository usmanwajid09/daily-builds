# fry_readability_analyzer

Fry Readability Graph: grade level (1-17) from the average number of
sentences and syllables per 100 words. The original method reads the grade
off a printed graph; this module uses a documented linear approximation
fitted to the graph's grade bands:

`grade ~= 0.18 * syllables_per_100 - 0.30 * sentences_per_100 - 14.2`,
clamped to 1-17. Expect agreement with a by-eye graph reading to within
about a grade near band boundaries. Averages are taken over the whole text
and scaled to 100 words (instead of three separate 100-word samples), so
short texts work too. Points outside the graph's plotted range
(108-182 syllables, 2.5-25 sentences per 100 words) are flagged via
`in_graph_range=False` and extrapolated. Syllables use a vowel-group
heuristic.

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from fry_readability_analyzer.fry_readability_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result["grade_estimate"], result["interpretation"])
```

API: `analyze_text, fry_score, estimate_fry_grade, in_graph_range,
interpret_fry, count_syllables, tokenize_words, split_sentences,
GRAPH_SYLLABLE_RANGE, GRAPH_SENTENCE_RANGE`.

## Demo

```bash
python fry_readability_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_fry_readability_analyzer.py -v
```

# raygor_readability_analyzer

Raygor Estimate Graph: grade level from the number of long words (6+
letters) and sentences per 100 words — a Fry-style graph that avoids
syllable counting. The original method reads the grade off a printed graph;
this module uses a documented linear approximation fitted to the graph's
grade bands:

`grade ~= 0.30 * long_words_per_100 - 0.25 * sentences_per_100 + 4.25`,
clamped to 1-17. Expect agreement with a by-eye graph reading to within
about a grade near band boundaries. Averages are taken over the whole text
and scaled to 100 words (instead of three separate 100-word samples), so
short texts work too. Points outside the graph's plotted range
(0-52 long words, 2.5-25 sentences per 100 words) are flagged via
`in_graph_range=False` and extrapolated.

Standard library only (`re`, `math`). Empty text, text with no words, and
non-string input raise `ValueError` with a clear message.

## Usage

```python
from raygor_readability_analyzer.raygor_readability_analyzer import analyze_text

result = analyze_text("The cat sat on the mat. The dog ran in the sun.")
print(result["grade_estimate"], result["interpretation"])
```

API: `analyze_text, raygor_score, estimate_raygor_grade, in_graph_range,
interpret_raygor, is_long_word, find_long_words, count_syllables,
tokenize_words, split_sentences, LONG_WORD_MIN_LETTERS,
GRAPH_LONG_WORD_RANGE, GRAPH_SENTENCE_RANGE`.

## Demo

```bash
python raygor_readability_analyzer/demo.py
```

Compares a simple passage against a dense academic-style passage.

## Tests

```bash
python -m pytest tests/test_raygor_readability_analyzer.py -v
```

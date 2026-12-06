# keyword_in_context

A keyword-in-context (KWIC) concordance: find every occurrence of a
word in a corpus and show the words around it, so you can see how the
word is actually used. Case-insensitive matching is the default, and
the keyword can also be a regular expression.

## Usage

```python
from keyword_in_context import Concordance, find_keyword

corpus = open("hamlet.txt").read()
conc = Concordance(corpus)

# Aligned concordance lines, 4 words of context each side.
for line in conc.concordance("to", window=4):
    print(line)

# Raw matches with line / position metadata.
for hit in conc.search(r"\bs\w+", window=2, regex=True):
    print(hit.line_no, hit)  # line 2: mind to [suffer]
```

`find_keyword(keyword, corpus, window=5, case_sensitive=False,
regex=False)` works the same way without building a `Concordance`
first. The corpus can be a multi-line string or a list of lines.
Each match is a `ConcordanceLine` with `left`, `keyword`, `right`,
`line_no` and `position` fields.

Input validation: an empty keyword, a negative window, an empty
corpus or an invalid regex all raise `ValueError` with a clear
message; a non-string corpus raises `TypeError`.

## How to run

```bash
python keyword_in_context/demo.py
python -m pytest tests/test_keyword_in_context.py
```

## Example output

```
KWIC concordance for 'to' (window = 4 words each side)
============================================================
                      [To] be, or not to
        To be, or not [to] be, that is the
   nobler in the mind [to] suffer
                   Or [to] take arms against a
by opposing end them. [To] die, to sleep
    end them. To die, [to] sleep
       and by a sleep [to] say we end

Regex search for words starting with 's' (window = 2):
  line 2: mind to [suffer]
  line 3: The [slings] and arrows
  line 4: against a [sea] of troubles
  line 5: die, to [sleep]
  line 6: by a [sleep] to say
  line 6: sleep to [say] we end
  line 7: thousand natural [shocks]

Occurrences of 'to': 7
Occurrences of 'the': 5
```

# text_chunker

A noun-phrase chunker over POS-tagged text, implemented from scratch
in pure Python (standard library only). It groups a flat sequence of
`(word, tag)` pairs into phrases using a small regex-style grammar
over the tags.

## How it works

A grammar rule is a label plus a pattern like `DT? JJ* NN+`: each
element is a tag name (matched by prefix, so `NN` also matches `NNS`
and `NNP` -- or a full regex such as `NN.*`) with a quantifier `?`
(0 or 1), `*` (0 or more) or `+` (1 or more). The default grammar
finds simple noun phrases; pass your own grammar to chunk other
phrase types. Scanning is left to right and greedy, and chunks never
overlap: the first rule that matches at a position wins.

Input is pre-tagged text -- a list of `(word, tag)` pairs, or a string
of `word/TAG` tokens. A tiny built-in heuristic tagger (`simple_tag`)
is included so raw text can be chunked too, but its tags are rough --
for serious use, tag with a real tagger first.

## Usage

```python
from text_chunker import TextChunker, chunk_text, simple_tag

tagged = [("The", "DT"), ("quick", "JJ"), ("brown", "JJ"),
          ("fox", "NN"), ("jumps", "VBZ")]
chunker = TextChunker()
chunker.chunk(tagged)
# [Chunk('NP', 0:4, 'The quick brown fox')]
chunker.to_tree(tagged)
# "(S (NP The/DT quick/JJ brown/JJ fox/NN) jumps/VBZ)"

chunk_text("The/DT quick/JJ fox/NN jumps/VBZ")
# [Chunk('NP', 0:3, 'The quick fox')]

# Custom grammar: verb phrases and prepositional phrases.
TextChunker({"VP": "VBZ RB?", "PP": "IN DT? JJ* NN+"})

# Raw text via the heuristic tagger.
simple_tag("The quick brown fox".split())
```

Input validation: empty input, malformed `(word, tag)` pairs,
malformed `word/TAG` tokens, an empty grammar and an invalid pattern
all raise `ValueError` with a clear message.

## How to run

```bash
python text_chunker/demo.py
python -m pytest tests/test_text_chunker.py
```

## Example output

```
Noun-phrase chunker demo
========================

Tagged input:
  The/DT quick/JJ brown/JJ fox/NN jumps/VBZ over/IN the/DT lazy/JJ dog/NN

Found 2 noun phrases:
  NP [0:4] 'The quick brown fox'
  NP [6:9] 'the lazy dog'

Tree:
  (S (NP The/DT quick/JJ brown/JJ fox/NN) jumps/VBZ over/IN (NP the/DT lazy/JJ dog/NN))

Same sentence as word/TAG text:
  [Chunk('NP', 0:4, 'The quick brown fox'), Chunk('NP', 6:9, 'the lazy dog')]

Raw text via the built-in heuristic tagger:
  The/DT quick/NN brown/NN fox/NN jumps/VBZ over/IN the/DT lazy/NN dog/NN
  (S (NP The/DT quick/NN brown/NN fox/NN) jumps/VBZ over/IN (NP the/DT lazy/NN dog/NN))
```

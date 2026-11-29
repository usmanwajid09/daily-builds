# pos_tagger_hmm

Hidden Markov Model part-of-speech tagger with Viterbi decoding,
trained on a small built-in hand-tagged corpus (40 sentences, 263
tokens, 10 tags). No external data, standard library only.

## What it does

- Tags each word with one of `DET NOUN VERB ADJ ADV PRON PREP CONJ
  NUM PUNCT`.
- **Viterbi decoding** in log space over add-k smoothed transition
  and emission probabilities learned from the built-in corpus.
- **Unknown-word handling** — words never seen in training get
  emission probabilities from suffix heuristics (`-ly` → ADV,
  `-tion`/`-ness` → NOUN, `-ed`/`-ing` → VERB, `-ous`/`-ful` →
  ADJ), an open-class prior, a capital-letter cue for proper nouns,
  and a digit cue for numbers.
- `accuracy(tagged_sentences)` scores the tagger against gold
  `(word, tag)` sentences.
- Accepts a string (punctuation split off automatically) or a list
  of words.

Bad input raises clear errors: `ValueError` for empty sentences or
an empty training corpus, `TypeError` for wrong types.

## How to run

```bash
python pos_tagger_hmm/demo.py
python -m pytest tests/test_pos_tagger_hmm.py -q
```

## Example output

```
Training corpus: 40 sentences, 263 tokens, 10 tags

  The quick brown fox jumps over the lazy dog.
  The/DET quick/ADJ brown/ADJ fox/NOUN jumps/VERB over/PREP the/DET lazy/ADJ dog/NOUN ./PUNCT
  The children played happily in the garden.
  The/DET children/NOUN played/VERB happily/ADV in/PREP the/DET garden/NOUN ./PUNCT
  She quietly opened the mysterious wooden door.
  She/PRON quietly/ADV opened/VERB the/DET mysterious/ADJ wooden/ADJ door/NOUN ./PUNCT

Accuracy on training corpus: 97.3%

Unknown-word handling (suffix heuristics):
  The wizard enchanted the dragon magically.
  The/DET wizard/NOUN enchanted/VERB the/DET dragon/NOUN magically/ADV ./PUNCT
```

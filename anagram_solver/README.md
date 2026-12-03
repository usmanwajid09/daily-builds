# Anagram Solver

Anagram finder over a built-in list of 1,020 common English words
(embedded in the module, so no data files are needed). Words are
indexed by their sorted-letter signature, so finding anagrams is a
single dictionary lookup.

## How it works

Each word's signature is its letters sorted alphabetically
(`listen` -> `eilnst`). All words sharing a signature are anagrams
of each other, so the index maps signature -> word list. `find_anagrams`
looks up the query's signature and returns the group minus the query
itself; `find_anagram_groups` returns every group with at least two
words, longest first.

## Run

```bash
python anagram_solver/demo.py
python -m pytest tests/test_anagram_solver.py
```

## Example output

```
Built-in word list: 1020 words
Anagrams of 'listen': ['enlist', 'inlets', 'silent', 'tinsel']
Anagrams of 'race': ['acre', 'care']
Anagrams of 'stop': ['post', 'pots', 'spot', 'tops']
Anagrams of 'night': ['thing']
is_anagram('listen', 'silent'): True
is_anagram('listen', 'enlist'): True
is_anagram('race', 'care'): True
is_anagram('hello', 'world'): False
Anagram groups (size >= 2): 37
Largest groups:
  enlist, inlets, listen, silent, tinsel
  post, pots, spot, stop, tops
  east, eats, seat, teas
  leap, pale, peal, plea
  least, stale, steal, tales
```

## API

- `WORD_LIST` — the built-in word list (1,020 words)
- `build_index(word_list=None)` — `{signature: [words]}`
- `find_anagrams(word, word_list=None)` — anagrams of *word*, excluding itself
- `is_anagram(word1, word2)` — True if they are anagrams (a word is
  never an anagram of itself)
- `find_anagram_groups(word_list=None, min_size=2)` — all groups of
  at least *min_size* words

Empty, non-alphabetic or non-string queries raise `ValueError`/
`TypeError` with a clear message.

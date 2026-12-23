# trie_autocomplete

A trie (prefix tree) with frequency-ranked autocomplete. Words are stored
case-insensitively; re-inserting a word adds to its frequency.

## Usage

```python
from trie_autocomplete.trie_autocomplete import Trie

trie = Trie()
trie.insert("apple", 50)
trie.insert("apply", 35)
trie.autocomplete("app")   # ['apple', 'apply']  (ranked by frequency)
trie.search("apple")       # True
trie.starts_with("ap")     # True
trie.delete("apple")       # True
trie.word_count            # 1
```

## API

- `insert(word, frequency=1)` — add a word / bump its frequency
- `search(word)` / `word in trie` — exact-word lookup
- `starts_with(prefix)` — any word with this prefix?
- `autocomplete(prefix, limit=5)` — completions ranked by frequency, then A–Z
- `frequency(word)`, `delete(word)`, `word_count`, `len(trie)`

Invalid input (empty/non-string word, non-positive frequency or limit)
raises `TypeError`/`ValueError` with a clear message.

Run the demo: `python trie_autocomplete/demo.py`

"""Demo: frequency-ranked autocomplete over a small vocabulary."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trie_autocomplete.trie_autocomplete import Trie


def main():
    trie = Trie()
    for word, freq in [("apple", 50), ("app", 30), ("application", 20),
                       ("apply", 35), ("banana", 40), ("band", 10),
                       ("bandana", 5), ("cat", 25)]:
        trie.insert(word, freq)
    print(f"words stored: {trie.word_count}")
    for prefix in ("app", "ban", "ca", "z"):
        print(f"autocomplete({prefix!r}) -> {trie.autocomplete(prefix)}")
    print(f"top overall: {trie.autocomplete('', limit=3)}")
    trie.delete("apple")
    print(f"after deleting 'apple': autocomplete('app') -> "
          f"{trie.autocomplete('app')}, count={trie.word_count}")


if __name__ == "__main__":
    main()

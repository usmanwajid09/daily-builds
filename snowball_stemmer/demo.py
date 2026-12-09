"""Demo: stem a list of English words with Snowball/Porter2."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snowball_stemmer.snowball import stem, stem_text

WORDS = ["caresses", "ponies", "ties", "cats", "agreed", "plastered",
         "motoring", "hopping", "falling", "happy", "relational",
         "conditional", "vietnamization", "hopefulness", "triplicate",
         "revival", "allowance", "probate", "rate", "controll", "roll",
         "skies", "dying", "generously", "communism"]


def main():
    for word in WORDS:
        print(f"{word:16s} -> {stem(word)}")
    print("text:", stem_text("The cats were happily running and jumping"))
    return [stem(w) for w in WORDS]


if __name__ == "__main__":
    main()

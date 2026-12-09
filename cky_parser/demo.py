"""Demo: CKY-parse an ambiguous sentence (PP-attachment)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cky_parser.cky import EXAMPLE_GRAMMAR, CKYParser, format_tree

SENTENCE = "the dog saw the cat in the park"


def main():
    parser = CKYParser(EXAMPLE_GRAMMAR, start="S")
    trees = parser.parse(SENTENCE)
    print("sentence:", SENTENCE)
    print("recognized:", parser.recognize(SENTENCE),
          "| parses:", parser.count_parses(SENTENCE))
    for tree in trees:
        print(" ", format_tree(tree))
    print("ungrammatical 'dog the saw':",
          parser.recognize("dog the saw"))
    return trees


if __name__ == "__main__":
    main()

"""Demo: resolve pronouns in two short paragraphs."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coreference_simple import resolve_coreference

PARAGRAPHS = [
    "Mary picked up the book. She opened it. John saw Mary and he smiled at her.",
    "The students finished their project. They presented it to the teachers.",
]


def main():
    print("Simple coreference demo")
    print("=======================")
    total = resolved = 0
    for paragraph in PARAGRAPHS:
        print(f"\n{paragraph}")
        for m in resolve_coreference(paragraph):
            total += 1
            resolved += m.antecedent is not None
            print(f"  {m.pronoun:<8} -> {m.antecedent} (score {m.score})")
    print(f"\nResolved {resolved}/{total} pronouns to an antecedent")


if __name__ == "__main__":
    main()

"""Demo: Lesk word-sense disambiguation (simplified vs extended).

Runs standalone from any directory.
"""
import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from lesk_wsd.lesk import disambiguate, rank_senses  # noqa: E402

EXAMPLES = [
    ("bank", "She deposited her savings and applied for a loan at the bank."),
    ("bank", "We sat on the muddy river bank and watched the boats pass."),
    ("bat", "The batsman swung his bat and hit the ball for a six."),
    ("bat", "A bat flew out of the dark cave at night hunting insects."),
    ("light", "The suitcase was light enough to carry with one hand."),
    ("light", "Turn on the light so we can see the room."),
    ("plant", "She watered the green plant on the windowsill every day."),
    ("plant", "The car plant employs thousands of workers in the city."),
    ("crane", "The crane lifted the steel beam onto the roof."),
    ("crane", "A crane waded through the shallow marsh looking for fish."),
    # Extended Lesk shines here: simplified ties bank#1 and bank#3 at 1,
    # extended pulls in bank#3's related words and bank#1 wins outright.
    ("bank", "The bank keeps a record of every approved deposit."),
]


def show(word, context):
    print(f"\nWord: {word!r}")
    print(f"Context: {context}")
    for method in ("simplified", "extended"):
        best = disambiguate(word, context, method=method)
        ranked = rank_senses(word, context, method=method)
        print(f"  [{method}] -> {best['sense_id']} (score {best['score']})")
        print(f"      gloss: {best['gloss']}")
        print(f"      overlap words: {', '.join(best['overlap_words']) or '-'}")
        print(
            "      all scores: "
            + ", ".join(f"{r['sense_id']}={r['score']}" for r in ranked)
        )


def main():
    print("Lesk word-sense disambiguation — simplified vs extended")
    print("=" * 62)
    for word, context in EXAMPLES:
        show(word, context)


if __name__ == "__main__":
    main()

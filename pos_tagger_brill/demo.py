"""Demo: Brill tagger trained on a tiny corpus, then tagging new text.

The training data is deliberately small, so the learned rules are easy
to read: the baseline tags every word with its most frequent tag, and
the transformations fix the systematic mistakes (e.g. "saw" after "I"
is a verb, not a noun).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pos_tagger_brill import BrillTagger

TRAIN = [
    [("The", "DT"), ("cat", "NN"), ("sat", "VBD"), ("on", "IN"), ("the", "DT"), ("mat", "NN")],
    [("The", "DT"), ("dog", "NN"), ("sat", "VBD"), ("on", "IN"), ("the", "DT"), ("rug", "NN")],
    [("I", "PRP"), ("saw", "VBD"), ("the", "DT"), ("saw", "NN")],
    [("I", "PRP"), ("saw", "VBD"), ("a", "DT"), ("bird", "NN")],
    [("The", "DT"), ("bird", "NN"), ("saw", "NN"), ("the", "DT"), ("cat", "NN")],
    [("She", "PRP"), ("runs", "VBZ"), ("fast", "RB")],
    [("He", "PRP"), ("runs", "VBZ"), ("fast", "RB")],
    [("The", "DT"), ("quick", "JJ"), ("brown", "JJ"), ("fox", "NN"), ("jumps", "VBZ")],
]

TEST_SENTENCES = [
    ["The", "dog", "saw", "the", "bird"],
    ["I", "saw", "the", "saw"],
    ["She", "runs", "fast"],
]


def _accuracy(tagger, sentences):
    correct = total = 0
    for sent in sentences:
        words = [w for w, _ in sent]
        gold = [t for _, t in sent]
        for (_, pred), truth in zip(tagger.tag(words), gold):
            total += 1
            correct += pred == truth
    return correct, total


def main():
    tagger = BrillTagger()
    tagger.train(TRAIN, max_rules=20, min_gain=1)
    correct, total = _accuracy(tagger, TRAIN)
    print("Brill tagger demo")
    print("=================")
    print()
    print(f"Training accuracy: {correct}/{total} = {correct / total:.0%}")
    print(f"Learned {len(tagger.rules)} transformation rules:")
    for from_tag, to_tag, template, value in tagger.rules:
        print(f"  {from_tag} -> {to_tag}  when {template} == {value!r}")
    print()
    for words in TEST_SENTENCES:
        print(f"  {' '.join(words)}")
        print(f"  -> {tagger.tag(words)}")
        print()


if __name__ == "__main__":
    main()

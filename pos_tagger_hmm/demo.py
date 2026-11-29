"""Demo: HMM part-of-speech tagging with Viterbi decoding.

Tags a familiar sentence (all words seen in training), a sentence with
unseen words (suffix heuristics kick in), and reports training-set
accuracy via held-out-style scoring on the built-in corpus.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pos_tagger_hmm import POSTaggerHMM, TRAINING_CORPUS

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "The children played happily in the garden.",
    "She quietly opened the mysterious wooden door.",
]


def show(tagger, sentence):
    tagged = tagger.tag(sentence)
    print(" ", sentence)
    print(" ", " ".join("%s/%s" % (word, tag) for word, tag in tagged))


def main():
    tagger = POSTaggerHMM()
    print("Training corpus: %d sentences, %d tokens, %d tags"
          % (len(TRAINING_CORPUS),
             sum(len(s) for s in TRAINING_CORPUS),
             len(set(t for s in TRAINING_CORPUS for _, t in s))))
    print()
    for sentence in SENTENCES:
        show(tagger, sentence)
    print()
    # Accuracy on the training corpus itself (sanity check that Viterbi
    # recovers the tags the model was trained on).
    acc = tagger.accuracy(TRAINING_CORPUS)
    print("Accuracy on training corpus: %.1f%%" % (100 * acc))
    print()
    print("Unknown-word handling (suffix heuristics):")
    show(tagger, "The wizard enchanted the dragon magically.")


if __name__ == "__main__":
    main()

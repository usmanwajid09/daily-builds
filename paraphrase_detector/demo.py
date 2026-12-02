"""Demo: paraphrase detection on identical, paraphrased and unrelated pairs."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paraphrase_detector.model import ParaphraseDetector

PAIRS = [
    ("The cat sat on the mat all afternoon.",
     "The cat sat on the mat all afternoon.", True),
    ("The quick brown fox jumps over the lazy dog.",
     "A fast brown fox leaps over the lazy dog.", True),
    ("Machine learning models need large amounts of training data.",
     "Training a machine learning model requires lots of data.", True),
    ("The quick brown fox jumps over the lazy dog.",
     "Quantum computers use qubits to solve problems faster.", False),
    ("I love drinking coffee in the morning.",
     "The stock market crashed after the interest rate hike.", False),
    ("She bought a red bicycle yesterday.",
     "Yesterday she purchased a red bike.", True),
]


def main():
    detector = ParaphraseDetector()
    detector.fit([a for a, _, _ in PAIRS] + [b for _, b, _ in PAIRS])
    correct = 0
    for text_a, text_b, expected in PAIRS:
        result = detector.compare(text_a, text_b)
        ok = result["is_paraphrase"] == expected
        correct += ok
        print("A: %s" % text_a)
        print("B: %s" % text_b)
        print("  TF-IDF cosine: %.4f, token overlap: %.4f, word order: %.4f"
              % (result["tfidf_cosine"], result["token_overlap"],
                 result["word_order"]))
        print("  Combined score: %.4f -> %s (expected paraphrase: %s) %s"
              % (result["combined_score"], result["verdict"], expected,
                 "OK" if ok else "WRONG"))
        print()
    print("Accuracy: %d/%d = %.3f" % (correct, len(PAIRS), correct / len(PAIRS)))


if __name__ == "__main__":
    main()

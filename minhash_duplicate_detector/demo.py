"""Demo: near-duplicate detection over a small document set."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minhash_duplicate_detector.model import MinHashDuplicateDetector

DOCS = {
    "doc_a": ("The quick brown fox jumps over the lazy dog near the river "
              "bank on a bright sunny morning in the month of June."),
    "doc_b": ("The quick brown fox jumps over the lazy dog near the river "
              "bank on a bright sunny morning in the month of July."),
    "doc_c": ("The quick brown fox jumps over the lazy dog near the river "
              "bank on a bright sunny morning while birds sang loudly."),
    "doc_d": ("Quantum computers use qubits and superposition to perform "
              "certain calculations far faster than classical machines."),
    "doc_e": ("Machine learning models need large amounts of labelled "
              "training data to generalise to unseen examples reliably."),
}


def main():
    detector = MinHashDuplicateDetector()
    for doc_id, text in DOCS.items():
        detector.add_document(doc_id, text)
    print("Documents indexed: %d" % len(DOCS))
    print("LSH candidate pairs: %s" % detector.candidate_pairs())
    print()
    duplicates = detector.find_duplicates(threshold=0.5)
    print("Near-duplicates (threshold 0.5): %d pair(s)" % len(duplicates))
    for dup in duplicates:
        print("  %s <-> %s: estimated Jaccard %.4f, exact Jaccard %.4f"
              % (dup["doc_a"], dup["doc_b"], dup["estimated_jaccard"],
                 dup["exact_jaccard"]))
    print()
    print("Exact Jaccard doc_a vs doc_d (unrelated): %.4f"
          % detector.exact_jaccard("doc_a", "doc_d"))
    print("Estimated Jaccard doc_a vs doc_b: %.4f"
          % detector.jaccard_estimate(detector.signature("doc_a"),
                                      detector.signature("doc_b")))


if __name__ == "__main__":
    main()

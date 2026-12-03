"""Demo: Complement Naive Bayes on a synthetic 3-class text corpus."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from complement_nb.model import ComplementNB, make_synthetic_corpus

EXAMPLE_DOCS = [
    ("goal striker penalty victory fans cheered in the stadium", "sports"),
    ("the server database algorithm runs the python code", "technology"),
    ("chef baked bread with spices in the kitchen oven", "cooking"),
    ("zebra quantum blorp flibberty", None),  # only unseen words
]


def main():
    train_docs, train_labels, test_docs, test_labels = make_synthetic_corpus()
    clf = ComplementNB(alpha=1.0)
    clf.fit(train_docs, train_labels)
    train_acc = clf.score(train_docs, train_labels)
    test_acc = clf.score(test_docs, test_labels)
    print("Complement Naive Bayes (alpha=1.0) on synthetic text corpus")
    print("Classes: %s" % (list(clf.classes_),))
    print("Vocabulary size: %d words" % clf.n_features_in_)
    print("Train docs: %d, test docs: %d"
          % (len(train_docs), len(test_docs)))
    print("Train accuracy: %.3f (%d/%d)"
          % (train_acc, int(round(train_acc * len(train_docs))),
             len(train_docs)))
    print("Test accuracy:  %.3f (%d/%d)"
          % (test_acc, int(round(test_acc * len(test_docs))),
             len(test_docs)))
    print()
    print("Example predictions:")
    docs = [doc for doc, _ in EXAMPLE_DOCS]
    preds = clf.predict(docs)
    probas = clf.predict_proba(docs)
    for (doc, true_label), pred, proba in zip(EXAMPLE_DOCS, preds, probas):
        best = {str(c): round(float(p), 3)
                for c, p in zip(clf.classes_, proba)}
        print('  "%s"' % doc)
        print("    -> %s %s (true: %s)"
              % (pred, best, true_label if true_label else "unseen words"))


if __name__ == "__main__":
    main()

"""Demo: top collocations in a small ML-flavoured corpus."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collocation_finder import find_collocations

CORPUS = """
Machine learning models learn from data. Deep learning is a branch of
machine learning. Natural language processing uses machine learning
models, and natural language processing tasks include text mining.
Data mining and text mining both extract patterns from data. Neural
networks power deep learning, and neural networks need training data.
Machine learning engineers tune neural networks for natural language
processing and computer vision. Computer vision models also use deep
learning and large training data sets.
"""


def main():
    print("Collocation finder demo")
    print("=======================")
    for measure in ("pmi", "chi_square", "log_likelihood"):
        print(f"\nTop 5 by {measure}:")
        for c in find_collocations(CORPUS, min_count=2, top_n=5, measure=measure):
            print(f"  {' '.join(c.bigram):<28} count={c.count} "
                  f"pmi={c.pmi:.2f} chi2={c.chi_square:.1f} llr={c.log_likelihood:.1f}")
    top = find_collocations(CORPUS, min_count=2, top_n=1, measure="log_likelihood")[0]
    print(f"\nStrongest collocation (log-likelihood): {' '.join(top.bigram)!r} "
          f"count={top.count}, llr={top.log_likelihood:.1f}")


if __name__ == "__main__":
    main()

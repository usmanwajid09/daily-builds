"""Demo: PMI collocations in a short paragraph."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pointwise_mutual_info_text.pointwise_mutual_info_text import (
    find_collocations,
)

TEXT = """
machine learning models learn from data and deep learning models learn
representations from large data sets neural networks power deep learning
while machine learning also uses decision trees and random forests the
data science team builds machine learning pipelines for the data platform
"""


def main():
    print(f"{'bigram':<24} {'count':>5} {'PMI':>7} {'NPMI':>7}")
    results = find_collocations(TEXT, min_count=2, top_n=8,
                                exclude_stopwords=True)
    for row in results:
        bigram = " ".join(row["bigram"])
        print(f"{bigram:<24} {row['count']:>5} "
              f"{row['pmi']:>7.3f} {row['npmi']:>7.3f}")
    return results


if __name__ == "__main__":
    main()

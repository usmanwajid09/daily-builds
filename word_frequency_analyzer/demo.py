"""Demo: analyse the built-in sample text with stopwords removed.

Prints the token counts, the top 10 words, the hapax legomena count,
and the Zipf-law log-log fit (slope near -1 means Zipf's law holds).
"""

import os
import sys

# Allow running as a plain script (`python word_frequency_analyzer/demo.py`):
# make the repo root importable so `word_frequency_analyzer` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from word_frequency_analyzer.model import SAMPLE_TEXT, WordFrequencyAnalyzer


def main():
    analyzer = WordFrequencyAnalyzer(SAMPLE_TEXT, remove_stopwords=True)
    print(f"total tokens (stopwords removed): {analyzer.total_tokens}")
    print(f"unique tokens: {analyzer.unique_tokens}")
    print("top 10 words:")
    for rank, (word, count) in enumerate(analyzer.most_common(10), 1):
        print(f"  {rank:>2}. {word:<12} {count}")
    hapax = analyzer.hapax_legomena()
    print(f"hapax legomena (words seen once): {analyzer.hapax_count()}")
    print(f"  examples: {', '.join(hapax[:8])}")
    fit = analyzer.zipf_fit()
    print("Zipf fit (log frequency vs log rank):")
    print(f"  slope {fit['slope']:.3f} (Zipf's law predicts about -1)")
    print(f"  correlation {fit['correlation']:.3f}, "
          f"R-squared {fit['r_squared']:.3f}")
    return analyzer


if __name__ == "__main__":
    main()

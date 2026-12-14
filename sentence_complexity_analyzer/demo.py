"""Demo: sentence complexity for simple vs complex prose."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentence_complexity_analyzer.sentence_complexity_analyzer import (
    analyze_text,
)

TEXT = (
    "The cat sat on the mat. "
    "The report was written by the committee because the data, which had "
    "been collected over several months, suggested that the policy, "
    "although well intentioned, was failing. "
    "She smiled."
)


def main():
    result = analyze_text(TEXT)
    for s in result["sentences"]:
        print(f"score {s['complexity_score']:>6.2f} ({s['level']:<12}) "
              f"words {s['word_count']:>2} clauses {s['clause_marker_count']} "
              f"passive {s['passive_count']}  {s['sentence'][:60]}")
    print(f"mean length {result['mean_sentence_length']:.2f}  "
          f"mean score {result['mean_complexity_score']:.2f}  "
          f"passive ratio {result['passive_sentence_ratio']:.2f}  "
          f"Flesch {result['flesch_reading_ease']:.1f}")
    return result


if __name__ == "__main__":
    main()

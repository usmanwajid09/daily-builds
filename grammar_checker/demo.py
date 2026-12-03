import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: rule-based grammar checker on text with planted errors."""

from grammar_checker.checker import check_text

ERROR_TEXT = (
    "he have a cat.  I saw dog in the park!! "
    "the the dog ran fast. she go to school every day. "
    "it was sunny. the birds sang."
)

CLEAN_TEXT = (
    "He has a cat. I saw the dog in the park. "
    "The dog ran fast. She goes to school every day. "
    "It was sunny. The birds sang."
)


def main():
    print("Text with planted errors:")
    print("  %s" % ERROR_TEXT)
    issues = check_text(ERROR_TEXT)
    print("Issues found: %d" % len(issues))
    for issue in issues:
        print("  [pos %d] %s: %s Suggestion: %s"
              % (issue["position"], issue["rule"], issue["message"],
                 issue["suggestion"]))
    print()
    print("Clean text:")
    print("  %s" % CLEAN_TEXT)
    print("Issues found in clean text: %d" % len(check_text(CLEAN_TEXT)))


if __name__ == "__main__":
    main()

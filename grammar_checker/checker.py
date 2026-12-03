"""Rule-based grammar checker.

Detects six common error types and returns a list of issues, each with
the rule name, character position, a message and a suggested fix:
  - double word ("the the")
  - subject-verb agreement ("he have", "they is")
  - missing article before a singular countable noun ("I saw dog")
  - repeated punctuation ("!!", "..", ",,")
  - double spaces
  - lowercase letter after a sentence-ending period
"""

import re

# Plural verb forms that are wrong after he/she/it.
_PLURAL_VERBS = (
    "are|have|were|go|do|eat|run|play|like|want|need|see|make|take|"
    "give|come|know|think|say|watch|read|write|speak|am|were"
)
# Singular verb forms that are wrong after I/we/they/you.
_SINGULAR_VERBS = "has|does|goes|is|was"

_ARTICLE_VERBS = (
    "saw|met|bought|found|adopted|borrowed|rented|chose|picked|"
    "ordered|ate|drove|painted|built|fixed|caught|watched"
)
_COUNTABLE_NOUNS = (
    "dog|cat|car|house|book|bike|computer|phone|table|chair|bird|"
    "child|movie|song|cake|gift|ball|hat|shirt|key|pen|letter|boat|"
    "tree|window|door|garden|horse|train|plane|ticket|dress|watch"
)


def _validate_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string, got %s" % type(text).__name__)
    if not text:
        raise ValueError("text must not be empty")


def _issue(rule, position, message, suggestion):
    return {
        "rule": rule,
        "position": position,
        "message": message,
        "suggestion": suggestion,
    }


def _check_double_word(text):
    issues = []
    for match in re.finditer(r"\b(\w+)\s+\1\b", text, flags=re.IGNORECASE):
        word = match.group(1)
        issues.append(_issue(
            "double-word", match.start(),
            "Repeated word %r." % word,
            "Use %r once." % word,
        ))
    return issues


def _check_subject_verb(text):
    issues = []
    pattern1 = re.compile(
        r"\b(he|she|it)\s+(%s)\b" % _PLURAL_VERBS, flags=re.IGNORECASE)
    for match in pattern1.finditer(text):
        subject, verb = match.group(1), match.group(2)
        issues.append(_issue(
            "subject-verb agreement", match.start(),
            "%r does not agree with the verb %r." % (subject, verb),
            "Use the third-person singular form of %r (e.g. %s)."
            % (verb, _third_person_singular(verb)),
        ))
    pattern2 = re.compile(
        r"\b(i|we|they|you)\s+(%s)\b" % _SINGULAR_VERBS, flags=re.IGNORECASE)
    for match in pattern2.finditer(text):
        subject, verb = match.group(1), match.group(2)
        if subject.lower() == "i" and verb.lower() == "was":
            continue  # "I was" is correct English.
        issues.append(_issue(
            "subject-verb agreement", match.start(),
            "%r does not agree with the verb %r." % (subject, verb),
            "Use the plural/base form of %r." % verb,
        ))
    return issues


def _third_person_singular(verb):
    verb = verb.lower()
    if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
        return verb[:-1] + "ies"
    if verb.endswith(("s", "x", "z", "ch", "sh", "o")):
        return verb + "es"
    if verb == "have":
        return "has"
    if verb == "do":
        return "does"
    if verb == "are":
        return "is"
    if verb == "were":
        return "was"
    if verb == "am":
        return "is"
    return verb + "s"


def _check_missing_article(text):
    issues = []
    pattern = re.compile(
        r"\b(%s)\s+(%s)\b" % (_ARTICLE_VERBS, _COUNTABLE_NOUNS),
        flags=re.IGNORECASE)
    for match in pattern.finditer(text):
        noun = match.group(2)
        issues.append(_issue(
            "missing article", match.start(2),
            "Singular countable noun %r has no article." % noun,
            "Write 'a %s' or 'the %s'." % (noun, noun),
        ))
    return issues


def _check_repeated_punctuation(text):
    issues = []
    for match in re.finditer(r"([!?])\1+|([,;:])\2+", text):
        punct = match.group(0)
        issues.append(_issue(
            "repeated punctuation", match.start(),
            "Repeated punctuation %r." % punct,
            "Use a single %r." % punct[0],
        ))
    for match in re.finditer(r"\.{2,}", text):
        if len(match.group(0)) == 3:
            continue  # "..." is a valid ellipsis.
        issues.append(_issue(
            "repeated punctuation", match.start(),
            "Repeated punctuation %r." % match.group(0),
            "Use a single '.' (or '...' for an ellipsis).",
        ))
    return issues


def _check_double_spaces(text):
    issues = []
    for match in re.finditer(r" {2,}", text):
        issues.append(_issue(
            "double space", match.start(),
            "%d spaces in a row." % len(match.group(0)),
            "Use a single space.",
        ))
    return issues


def _check_capitalisation(text):
    issues = []
    for match in re.finditer(r"(?<!\.)\.\s+([a-z])", text):
        issues.append(_issue(
            "capitalisation", match.start(1),
            "Sentence starts with lowercase %r." % match.group(1),
            "Capitalise %r." % match.group(1).upper(),
        ))
    return issues


_CHECKS = (
    _check_double_word,
    _check_subject_verb,
    _check_missing_article,
    _check_repeated_punctuation,
    _check_double_spaces,
    _check_capitalisation,
)


def check_text(text):
    """Return a list of issue dicts for *text*, sorted by position.

    Each issue has keys: rule, position, message, suggestion.
    Returns an empty list for clean text.
    """
    _validate_text(text)
    issues = []
    for check in _CHECKS:
        issues.extend(check(text))
    issues.sort(key=lambda issue: (issue["position"], issue["rule"]))
    return issues


def count_issues(text):
    """Number of grammar issues found in *text*."""
    return len(check_text(text))


__all__ = ["check_text", "count_issues"]

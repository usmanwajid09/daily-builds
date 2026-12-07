"""Simple pronoun coreference resolution with hand-written heuristics.

Candidate antecedents come from a small lexicon (known first names with
gender, common nouns as neuter, plural nouns) plus unknown capitalized
words. Each pronoun is linked to the best earlier candidate using
gender/number agreement (hard filter), recency, and a bonus for
candidates in subject position (first candidate of their sentence).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FEMALE_NAMES = {"mary", "alice", "sarah", "emma", "anna", "julia", "kate",
                "lisa", "nina", "rosa", "priya", "fatima", "aisha", "zara"}
MALE_NAMES = {"john", "bob", "david", "james", "michael", "robert", "ali",
              "ahmed", "omar", "peter", "paul", "tom", "sam", "usman"}
NEUTER_NOUNS = {"book", "dog", "cat", "car", "house", "company", "team",
                "city", "school", "computer", "phone", "table", "idea",
                "project", "report", "letter", "key", "door", "garden"}
PLURAL_NOUNS = {"students", "dogs", "cats", "books", "children", "people",
                "teachers", "engineers", "friends", "workers", "teams"}

# pronoun -> (gender, number); gender in {female, male, neuter, any}
PRONOUNS = {
    "she": ("female", "singular"), "her": ("female", "singular"),
    "hers": ("female", "singular"), "herself": ("female", "singular"),
    "he": ("male", "singular"), "him": ("male", "singular"),
    "his": ("male", "singular"), "himself": ("male", "singular"),
    "it": ("neuter", "singular"), "its": ("neuter", "singular"),
    "itself": ("neuter", "singular"),
    "they": ("any", "plural"), "them": ("any", "plural"),
    "their": ("any", "plural"), "theirs": ("any", "plural"),
    "themselves": ("any", "plural"),
}


@dataclass(frozen=True)
class Mention:
    pronoun: str
    antecedent: str | None
    sentence_index: int
    score: float


@dataclass
class _Candidate:
    text: str
    gender: str  # female / male / neuter / any / unknown
    number: str
    position: int
    sentence_index: int
    is_subject: bool


def _candidates(sentence: str, sent_idx: int, offset: int) -> list[_Candidate]:
    found = []
    for i, token in enumerate(re.findall(r"[A-Za-z']+", sentence)):
        low = token.lower()
        if low in PRONOUNS:
            continue
        if low in FEMALE_NAMES:
            gender, number = "female", "singular"
        elif low in MALE_NAMES:
            gender, number = "male", "singular"
        elif low in NEUTER_NOUNS:
            gender, number = "neuter", "singular"
        elif low in PLURAL_NOUNS:
            gender, number = "any", "plural"
        elif token[:1].isupper() and i > 0:
            gender, number = "unknown", "singular"  # unseen proper name
        else:
            continue
        found.append(_Candidate(token, gender, number, offset + i,
                                sent_idx, is_subject=not found))
    return found


def _compatible(pronoun: str, cand: _Candidate) -> bool:
    gender, number = PRONOUNS[pronoun]
    if cand.number != number:
        return False
    return gender == "any" or cand.gender in (gender, "unknown")


def resolve_coreference(text: str) -> list[Mention]:
    """Link each pronoun in ``text`` to its most likely antecedent."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("text must not be empty")
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]

    mentions: list[Mention] = []
    candidates: list[_Candidate] = []
    offset = 0
    for sent_idx, sentence in enumerate(sentences):
        tokens = re.findall(r"[A-Za-z']+", sentence)
        sent_candidates = _candidates(sentence, sent_idx, offset)
        for i, token in enumerate(tokens):
            low = token.lower()
            if low not in PRONOUNS:
                continue
            position = offset + i
            best, best_score = None, float("-inf")
            for cand in candidates + sent_candidates:
                if cand.position >= position or not _compatible(low, cand):
                    continue
                score = 10.0
                score -= 0.4 * (position - cand.position)          # recency
                score -= 2.0 * (sent_idx - cand.sentence_index)    # distance
                if cand.is_subject:
                    score += 3.0                                    # role
                if cand.gender == PRONOUNS[low][0]:
                    score += 2.0                                    # exact match
                if score > best_score:
                    best, best_score = cand, score
            mentions.append(Mention(
                token, best.text if best else None, sent_idx,
                round(best_score, 2) if best else 0.0))
        candidates.extend(sent_candidates)
        offset += len(tokens)
    return mentions

"""Simplified SPICE caption metric based on semantic tuples.

SPICE (Anderson et al., 2016) scores an image caption by parsing it into
semantic tuples -- objects, attributes of objects, and relations between
objects -- and computing the F1 overlap with the tuples parsed from the
reference captions.  The original uses a scene-graph parser; this version
uses small hand-built lexicons and simple positional rules, which is enough
to demonstrate the idea and works well on short, concrete captions.

Tuple shapes produced by :func:`parse_tuples`:

- ``("object", noun)``                e.g. ``("object", "cat")``
- ``("attribute", noun, adjective)``  e.g. ``("attribute", "cat", "red")``
- ``("relation", noun, prep, noun)``  e.g. ``("relation", "cat", "on", "mat")``
"""

import re

# Small lexicons.  Words outside every lexicon that are not stopwords or
# verbs are treated as candidate objects, so unseen nouns still count.
NOUNS = {
    "apple", "ball", "bed", "bench", "bicycle", "bird", "boat", "book",
    "bottle", "bowl", "box", "boy", "bridge", "bus", "cake", "car", "cat",
    "chair", "child", "city", "clock", "cow", "cup", "dog", "door",
    "elephant", "field", "flower", "food", "girl", "grass", "hat",
    "horse", "house", "kite", "lake", "laptop", "man", "mat", "mountain",
    "park", "person", "phone", "pizza", "plane", "plate", "river", "road",
    "rock", "room", "rug", "sheep", "shirt", "shoe", "sign", "sky",
    "snow", "street", "table", "train", "tree", "truck", "umbrella",
    "water", "window", "woman", "zebra",
}

ADJECTIVES = {
    "big", "black", "blue", "brown", "dark", "empty", "full", "green",
    "happy", "large", "little", "long", "new", "old", "orange", "pink",
    "purple", "red", "round", "sad", "short", "small", "tall", "white",
    "wooden", "yellow", "young",
}

PREPOSITIONS = {
    "above", "across", "against", "behind", "below", "beside", "between",
    "by", "in", "inside", "near", "next", "of", "off", "on", "over",
    "to", "under", "with", "without",
}

VERBS = {
    "are", "be", "been", "being", "eats", "eating", "flies", "flying",
    "holds", "holding", "is", "jumps", "jumping", "lies", "lying",
    "looks", "looking", "plays", "playing", "resting", "rests", "rides",
    "riding", "runs", "running", "sits", "sitting", "sleeps", "sleeping",
    "stands", "standing", "swims", "swimming", "walks", "walking", "was",
    "were",
}

STOPWORDS = {
    "a", "an", "and", "at", "for", "from", "her", "his", "it", "its",
    "or", "the", "their", "there", "this", "that", "two", "three",
}

_TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(caption):
    """Lowercase *caption* and return its alphabetic word tokens."""
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("caption must be a non-empty string")
    tokens = _TOKEN_RE.findall(caption.lower())
    if not tokens:
        raise ValueError("caption contains no alphabetic words")
    return tokens


def _is_noun(word):
    if word in NOUNS:
        return True
    return (
        word not in ADJECTIVES
        and word not in PREPOSITIONS
        and word not in VERBS
        and word not in STOPWORDS
        and len(word) > 2
    )


def parse_tuples(caption):
    """Parse *caption* into a set of object/attribute/relation tuples.

    Rules: every noun yields an object tuple; an adjective directly before
    a noun (or after a copula following the noun) yields an attribute
    tuple; a preposition between two nouns yields a relation tuple
    linking the nearest noun on each side.
    """
    tokens = tokenize(caption)
    noun_positions = [i for i, w in enumerate(tokens) if _is_noun(w)]
    if not noun_positions:
        raise ValueError(
            f"no recognizable objects in caption: {caption!r}")

    tuples = {("object", tokens[i]) for i in noun_positions}

    for i, word in enumerate(tokens):
        if word not in ADJECTIVES:
            continue
        # Adjective before a noun, allowing adjective chains:
        # "red cat", "small red cat" (both adjectives attach to "cat").
        j = i + 1
        while j < len(tokens) and tokens[j] in ADJECTIVES:
            j += 1
        if j < len(tokens) and _is_noun(tokens[j]):
            tuples.add(("attribute", tokens[j], word))
        # Adjective after a copula: "cat is red".
        elif i >= 2 and tokens[i - 1] in {"is", "are", "was", "were"} \
                and _is_noun(tokens[i - 2]):
            tuples.add(("attribute", tokens[i - 2], word))

    for i, word in enumerate(tokens):
        if word not in PREPOSITIONS:
            continue
        before = [j for j in noun_positions if j < i]
        after = [j for j in noun_positions if j > i]
        if before and after:
            tuples.add(("relation", tokens[before[-1]], word,
                        tokens[after[0]]))
    return tuples


def _validate_references(references):
    if isinstance(references, str) or not references:
        raise ValueError("references must be a non-empty list of captions")
    for ref in references:
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError("each reference must be a non-empty string")
    return list(references)


def spice_breakdown(candidate, references):
    """Return precision/recall/F1 and the tuple sets for one candidate.

    The reference tuple set is the union over all reference captions,
    matching SPICE's use of all available references.
    """
    references = _validate_references(references)
    candidate_tuples = parse_tuples(candidate)
    reference_tuples = set()
    for ref in references:
        reference_tuples |= parse_tuples(ref)

    matched = candidate_tuples & reference_tuples
    precision = len(matched) / len(candidate_tuples)
    recall = len(matched) / len(reference_tuples)
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else 0.0)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched": matched,
        "candidate_tuples": candidate_tuples,
        "reference_tuples": reference_tuples,
    }


def spice_score(candidate, references):
    """SPICE F1 score in [0, 1] for *candidate* against *references*."""
    return spice_breakdown(candidate, references)["f1"]


def corpus_spice(candidates, references_list):
    """Mean SPICE score over a corpus.

    *references_list[i]* is the list of reference captions for
    *candidates[i]*.
    """
    if isinstance(candidates, str) or not candidates:
        raise ValueError("candidates must be a non-empty list of captions")
    if not references_list or len(references_list) != len(candidates):
        raise ValueError(
            "references_list must have one entry per candidate "
            f"({len(candidates)} candidates, "
            f"{len(references_list) if references_list else 0} given)")
    scores = [spice_score(c, refs)
              for c, refs in zip(candidates, references_list)]
    return sum(scores) / len(scores)

"""Lesk word-sense disambiguation from scratch (stdlib only).

Implements the classic simplified Lesk algorithm and an extended variant
that also scores words from related senses' glosses and examples.

Public API:
    disambiguate(word, context, method="simplified") -> dict
    rank_senses(word, context, method="simplified") -> list[dict]
    simplified_lesk(word, context) -> list[dict]
    extended_lesk(word, context) -> list[dict]
"""

import re

__all__ = [
    "SENSES",
    "STOPWORDS",
    "tokenize",
    "simplified_lesk",
    "extended_lesk",
    "rank_senses",
    "disambiguate",
]

# Small built-in sense dictionary.  Each sense has an id, a gloss
# (definition), example sentences, and ids of related senses whose
# glosses/examples the extended Lesk variant also draws on.
SENSES = {
    "bank": [
        {
            "id": "bank#1",
            "gloss": "a financial institution that accepts deposits and lends money",
            "examples": [
                "She opened a savings account at the bank.",
                "The bank approved the mortgage for the new house.",
            ],
            "related": ["bank#3"],
        },
        {
            "id": "bank#2",
            "gloss": "the sloping land beside a river or lake",
            "examples": [
                "We sat on the river bank and watched the boats pass.",
                "The fishermen stood on the muddy bank of the stream.",
            ],
            "related": [],
        },
        {
            "id": "bank#3",
            "gloss": "a place where something is stored for future use",
            "examples": [
                "The hospital keeps a blood bank for emergencies.",
                "The data bank stores records for later retrieval.",
            ],
            "related": [],
        },
    ],
    "bat": [
        {
            "id": "bat#1",
            "gloss": "a wooden club used to hit the ball in baseball or cricket",
            "examples": [
                "The batsman swung his bat and hit a six.",
                "She gripped the baseball bat and waited for the pitch.",
            ],
            "related": [],
        },
        {
            "id": "bat#2",
            "gloss": "a nocturnal flying mammal with leathery wings",
            "examples": [
                "A bat flew out of the dark cave at dusk.",
                "The bat hunts insects at night using echolocation.",
            ],
            "related": [],
        },
    ],
    "light": [
        {
            "id": "light#1",
            "gloss": "the natural agent that makes things visible; illumination",
            "examples": [
                "The sunlight streamed through the window in the morning.",
                "Turn on the light so we can see the room.",
            ],
            "related": ["light#2"],
        },
        {
            "id": "light#2",
            "gloss": "a device that produces illumination, such as a lamp",
            "examples": [
                "He switched on the bedside lamp light before reading.",
                "The street light flickered above the empty road.",
            ],
            "related": [],
        },
        {
            "id": "light#3",
            "gloss": "not heavy; of little weight",
            "examples": [
                "The suitcase was light enough to carry with one hand.",
                "She packed a light jacket for the warm weather.",
            ],
            "related": [],
        },
    ],
    "plant": [
        {
            "id": "plant#1",
            "gloss": "a living organism that grows in soil and makes food from sunlight",
            "examples": [
                "She watered the green plant on the windowsill every day.",
                "The tomato plant grew tall in the garden soil.",
            ],
            "related": [],
        },
        {
            "id": "plant#2",
            "gloss": "a factory or industrial building where goods are made",
            "examples": [
                "The car plant employs thousands of workers in the city.",
                "A new chemical plant opened near the industrial estate.",
            ],
            "related": [],
        },
    ],
    "crane": [
        {
            "id": "crane#1",
            "gloss": "a large tall machine used for lifting heavy objects on building sites",
            "examples": [
                "The crane lifted the steel beam onto the roof.",
                "Workers operated the tower crane at the construction site.",
            ],
            "related": [],
        },
        {
            "id": "crane#2",
            "gloss": "a large bird with a long neck and long legs that lives near water",
            "examples": [
                "A crane waded through the shallow marsh looking for fish.",
                "The grey crane flew over the wetland at dawn.",
            ],
            "related": [],
        },
    ],
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at",
    "for", "with", "by", "from", "as", "is", "are", "was", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "he",
    "she", "they", "we", "you", "i", "his", "her", "their", "our", "my",
    "so", "can", "could", "will", "would", "do", "does", "did", "have",
    "has", "had", "not", "no", "if", "then", "than", "too", "very",
}

_WORD_RE = re.compile(r"[a-z]+")


def tokenize(text):
    """Lowercase word tokens from *text*, dropping stopwords.

    Raises TypeError for non-string input.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return {w for w in _WORD_RE.findall(text.lower()) if w not in STOPWORDS}


def _validate(word, context):
    if not isinstance(word, str):
        raise TypeError(f"word must be a string, got {type(word).__name__}")
    if not isinstance(context, str):
        raise TypeError(
            f"context must be a string, got {type(context).__name__}"
        )
    if not word.strip():
        raise ValueError("word must not be empty or whitespace only")
    if not context.strip():
        raise ValueError("context must not be empty or whitespace only")
    key = word.strip().lower()
    if key not in SENSES:
        raise ValueError(
            f"unknown word {word!r}; known words: {sorted(SENSES)}"
        )
    return key


def _sense_words(sense):
    """Tokens from one sense's gloss and example sentences."""
    text = " ".join([sense["gloss"]] + sense["examples"])
    return tokenize(text)


def _score_senses(word, context, extended=False):
    key = _validate(word, context)
    context_words = tokenize(context)
    # The target word itself must not inflate the overlap.
    context_words.discard(key)
    senses = SENSES[key]
    by_id = {s["id"]: s for s in senses}
    ranked = []
    for sense in senses:
        words = _sense_words(sense)
        if extended:
            for rel_id in sense.get("related", []):
                rel = by_id.get(rel_id)
                if rel is not None:
                    words |= _sense_words(rel)
        overlap = context_words & words
        ranked.append(
            {
                "sense_id": sense["id"],
                "gloss": sense["gloss"],
                "score": len(overlap),
                "overlap_words": sorted(overlap),
            }
        )
    # Highest score first; ties keep dictionary order (stable sort).
    ranked.sort(key=lambda r: -r["score"])
    return ranked


def simplified_lesk(word, context):
    """Rank all senses of *word* by overlap of context with gloss/example
    words. Returns a list of dicts, best sense first."""
    return _score_senses(word, context, extended=False)


def extended_lesk(word, context):
    """Like :func:`simplified_lesk`, but each sense also scores words from
    its related senses' glosses and examples."""
    return _score_senses(word, context, extended=True)


def rank_senses(word, context, method="simplified"):
    """Rank all senses of *word* in *context*.

    method: "simplified" or "extended". Returns a list of dicts with
    ``sense_id``, ``gloss``, ``score`` and ``overlap_words``, best first.
    """
    if not isinstance(method, str):
        raise TypeError(
            f"method must be a string, got {type(method).__name__}"
        )
    method = method.lower()
    if method == "simplified":
        return simplified_lesk(word, context)
    if method == "extended":
        return extended_lesk(word, context)
    raise ValueError(
        f"unknown method {method!r}; use 'simplified' or 'extended'"
    )


def disambiguate(word, context, method="simplified"):
    """Pick the best sense of *word* in *context*.

    Returns a dict with ``sense_id``, ``gloss``, ``score``,
    ``overlap_words`` and ``method``.  Ties are broken by dictionary order
    (the first sense listed wins).
    """
    ranked = rank_senses(word, context, method=method)
    best = ranked[0]
    return {
        "sense_id": best["sense_id"],
        "gloss": best["gloss"],
        "score": best["score"],
        "overlap_words": best["overlap_words"],
        "method": method.lower() if isinstance(method, str) else method,
    }

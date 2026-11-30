"""Roman Urdu <-> Urdu script transliteration (dictionary-based).

Converts between Roman Urdu (Urdu written with Latin letters, as
commonly typed in chats) and Urdu script (UTF-8).  A built-in
word dictionary covers common greetings, pronouns, verbs and
everyday nouns; words outside the dictionary are passed through
unchanged so nothing is silently lost.  Punctuation is mapped too
(, -> ، and ? -> ؟).
"""

import re

__all__ = [
    "ROMAN_TO_URDU",
    "URDU_TO_ROMAN",
    "roman_to_urdu",
    "transliterate",
    "urdu_to_roman",
]

# Roman Urdu (lower-case) -> Urdu script.
ROMAN_TO_URDU = {
    "salam": "سلام",
    "kaisa": "کیسا",
    "kaisi": "کیسی",
    "kya": "کیا",
    "hai": "ہے",
    "ho": "ہو",
    "main": "میں",
    "mein": "میں",
    "tum": "تم",
    "aap": "آپ",
    "mera": "میرا",
    "meri": "میری",
    "tumhara": "تمہارا",
    "tumhari": "تمہاری",
    "acha": "اچھا",
    "achi": "اچھی",
    "bura": "برا",
    "din": "دن",
    "raat": "رات",
    "ghar": "گھر",
    "dost": "دوست",
    "shukriya": "شکریہ",
    "khush": "خوش",
    "aaj": "آج",
    "kal": "کل",
    "paani": "پانی",
    "khana": "کھانا",
    "naam": "نام",
    "kaam": "کام",
    "waqt": "وقت",
    "mohabbat": "محبت",
    "dil": "دل",
    "zindagi": "زندگی",
    "duniya": "دنیا",
    "kitna": "کتنا",
    "kitni": "کتنی",
    "bahut": "بہت",
    "nahi": "نہیں",
    "han": "ہاں",
    "theek": "ٹھیک",
    "chalo": "چلو",
    "dekh": "دیکھ",
    "sun": "سن",
    "jaa": "جا",
    "aa": "آ",
    "kahan": "کہاں",
    "kab": "کب",
    "kaun": "کون",
    "kyun": "کیوں",
    "aur": "اور",
    "se": "سے",
    "ka": "کا",
    "ki": "کی",
    "ke": "کے",
}

# Urdu script -> Roman Urdu.  Built from ROMAN_TO_URDU; where two
# Roman spellings share one Urdu word (main/mein), the later entry
# wins, so "میں" maps back to "mein".
URDU_TO_ROMAN = {urdu: roman for roman, urdu in ROMAN_TO_URDU.items()}

_ROMAN_WORD_RE = re.compile(r"[A-Za-z]+")
# Urdu letters only (Arabic-script letters incl. Urdu-specific ones).
# Deliberately excludes Arabic punctuation in the same Unicode block
# (، U+060C, ؟ U+061F, etc.) so a word glued to punctuation still
# matches the dictionary entry on its own.
_URDU_WORD_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3]+")


def _validate_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")
    return text


def roman_to_urdu(text):
    """Transliterate Roman Urdu *text* into Urdu script.

    Unknown words are left unchanged.  Commas and question marks
    are converted to their Urdu forms (، and ؟).
    """
    _validate_text(text)
    converted = _ROMAN_WORD_RE.sub(
        lambda match: ROMAN_TO_URDU.get(match.group(0).lower(),
                                        match.group(0)),
        text,
    )
    return converted.replace(",", "،").replace("?", "؟")


def urdu_to_roman(text):
    """Transliterate Urdu-script *text* into Roman Urdu.

    Unknown words are left unchanged.  Urdu commas and question
    marks are converted back to , and ?.
    """
    _validate_text(text)
    converted = _URDU_WORD_RE.sub(
        lambda match: URDU_TO_ROMAN.get(match.group(0), match.group(0)),
        text,
    )
    return converted.replace("،", ",").replace("؟", "?")


def transliterate(text, direction):
    """Transliterate *text* in the given *direction*.

    *direction* must be "roman-to-urdu" or "urdu-to-roman".

    Raises:
        ValueError: for an unknown direction.
    """
    if direction == "roman-to-urdu":
        return roman_to_urdu(text)
    if direction == "urdu-to-roman":
        return urdu_to_roman(text)
    raise ValueError(
        "direction must be 'roman-to-urdu' or 'urdu-to-roman', "
        f"got {direction!r}"
    )

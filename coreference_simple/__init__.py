"""Simple pronoun coreference resolver."""

from coreference_simple.coreference_simple import (
    PRONOUNS,
    Mention,
    resolve_coreference,
)

__all__ = ["PRONOUNS", "Mention", "resolve_coreference"]

"""Shift-reduce dependency parser (arc-standard) from scratch."""

from dependency_parser.parser import (
    EXAMPLES,
    LEFT_ARC,
    RIGHT_ARC,
    SHIFT,
    Parser,
    Transition,
    is_valid_tree,
    oracle_action,
    parse,
    parse_sentence,
    to_conll,
    validate_gold_arcs,
)

__all__ = [
    "EXAMPLES",
    "LEFT_ARC",
    "RIGHT_ARC",
    "SHIFT",
    "Parser",
    "Transition",
    "is_valid_tree",
    "oracle_action",
    "parse",
    "parse_sentence",
    "to_conll",
    "validate_gold_arcs",
]

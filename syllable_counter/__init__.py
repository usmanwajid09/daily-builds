"""English syllable counting and haiku checking."""

from syllable_counter.syllable_counter import (
    EXCEPTIONS,
    HaikuResult,
    check_haiku,
    count_line,
    count_syllables,
    is_haiku,
)

__all__ = ["EXCEPTIONS", "HaikuResult", "check_haiku", "count_line",
           "count_syllables", "is_haiku"]

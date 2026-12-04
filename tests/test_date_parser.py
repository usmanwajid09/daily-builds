"""Tests for date_parser.parser (natural-language date parsing)."""

import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from date_parser.parser import parse_date

# Friday 4 December 2026.
REF = date(2026, 12, 4)


def test_relative_words():
    assert parse_date("today", reference=REF) == date(2026, 12, 4)
    assert parse_date("tomorrow", reference=REF) == date(2026, 12, 5)
    assert parse_date("yesterday", reference=REF) == date(2026, 12, 3)


def test_case_and_whitespace_tolerant():
    assert parse_date("  Tomorrow  ", reference=REF) == date(2026, 12, 5)
    assert parse_date("NEXT FRIDAY", reference=REF) == date(2026, 12, 11)


def test_in_offsets():
    assert parse_date("in 3 days", reference=REF) == date(2026, 12, 7)
    assert parse_date("in 2 weeks", reference=REF) == date(2026, 12, 18)
    assert parse_date("in 1 month", reference=REF) == date(2027, 1, 4)
    assert parse_date("in 1 day", reference=REF) == date(2026, 12, 5)


def test_ago_offsets():
    assert parse_date("3 days ago", reference=REF) == date(2026, 12, 1)
    assert parse_date("2 weeks ago", reference=REF) == date(2026, 11, 20)
    assert parse_date("1 month ago", reference=REF) == date(2026, 11, 4)


def test_next_weekday_strictly_after():
    # Reference is itself a Friday, so "next Friday" is a week later.
    assert parse_date("next Friday", reference=REF) == date(2026, 12, 11)
    assert parse_date("next Monday", reference=REF) == date(2026, 12, 7)
    assert parse_date("next Sunday", reference=REF) == date(2026, 12, 6)


def test_last_weekday_strictly_before():
    assert parse_date("last Monday", reference=REF) == date(2026, 11, 30)
    assert parse_date("last Friday", reference=REF) == date(2026, 11, 27)
    assert parse_date("last Sunday", reference=REF) == date(2026, 11, 29)


def test_this_weekday_on_or_after():
    # "this Friday" is today itself; "this Wednesday" is upcoming.
    assert parse_date("this Friday", reference=REF) == date(2026, 12, 4)
    assert parse_date("this Wednesday", reference=REF) == date(2026, 12, 9)
    assert parse_date("this Monday", reference=REF) == date(2026, 12, 7)


def test_month_steps():
    assert parse_date("next month", reference=REF) == date(2027, 1, 4)
    assert parse_date("last month", reference=REF) == date(2026, 11, 4)


def test_month_shift_clamps_day():
    # 31 Jan + 1 month -> 28 Feb 2026 (not an error, day is clamped).
    assert parse_date("in 1 month", reference=date(2026, 1, 31)) == \
        date(2026, 2, 28)
    assert parse_date("next month", reference=date(2026, 1, 31)) == \
        date(2026, 2, 28)


def test_iso_date():
    assert parse_date("2026-12-25") == date(2026, 12, 25)
    assert parse_date("2027-01-01") == date(2027, 1, 1)


def test_word_dates():
    assert parse_date("25 Dec 2026") == date(2026, 12, 25)
    assert parse_date("25 December 2026") == date(2026, 12, 25)
    assert parse_date("Dec 25, 2026") == date(2026, 12, 25)
    assert parse_date("December 25 2026") == date(2026, 12, 25)
    assert parse_date("25th Dec 2026") == date(2026, 12, 25)


def test_slash_date_day_first():
    assert parse_date("25/12/2026") == date(2026, 12, 25)
    assert parse_date("04/12/2026") == date(2026, 12, 4)


def test_unparseable_raises():
    with pytest.raises(ValueError, match="could not parse date"):
        parse_date("not a date")
    with pytest.raises(ValueError, match="unknown weekday"):
        parse_date("next someday", reference=REF)
    with pytest.raises(ValueError, match="could not parse date"):
        parse_date("in three days", reference=REF)


def test_invalid_calendar_date_raises():
    with pytest.raises(ValueError, match="invalid calendar date"):
        parse_date("2026-02-30")
    with pytest.raises(ValueError, match="invalid calendar date"):
        parse_date("31 Feb 2026")
    with pytest.raises(ValueError, match="invalid calendar date"):
        parse_date("32/12/2026")


def test_unknown_month_raises():
    with pytest.raises(ValueError, match="unknown month"):
        parse_date("25 Foo 2026")


def test_unknown_weekday_raises():
    with pytest.raises(ValueError, match="unknown weekday"):
        parse_date("next Funday", reference=REF)


def test_empty_text_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        parse_date("   ")


def test_non_string_raises():
    with pytest.raises(TypeError):
        parse_date(20261225)
    with pytest.raises(TypeError):
        parse_date("tomorrow", reference="2026-12-04")

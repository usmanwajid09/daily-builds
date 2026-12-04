"""Natural-language date parser, implemented from scratch.

Parses English date expressions relative to a reference date (today
by default) and returns a :class:`datetime.date`. Supported forms:

- relative words: ``today``, ``tomorrow``, ``yesterday``
- relative offsets: ``in 3 days``, ``in 2 weeks``, ``in 1 month``,
  ``3 days ago``, ``2 weeks ago``, ``1 month ago``
- weekdays: ``next Friday``, ``last Monday``, ``this Wednesday``
  (``next`` = the next occurrence strictly after the reference date,
  ``last`` = the most recent occurrence strictly before it,
  ``this`` = the upcoming occurrence on or after it)
- month steps: ``next month``, ``last month``
- absolute dates: ``2026-12-25`` (ISO), ``25 Dec 2026``,
  ``Dec 25, 2026``, ``25/12/2026`` (day-first)

Anything else raises :class:`ValueError` with a message naming the
input. Only the standard library is used.
"""

import calendar
import re
from datetime import date, timedelta

__all__ = ["parse_date"]

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7,
    "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

_WEEKDAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2, "thursday": 3, "thu": 3, "thur": 3,
    "thurs": 3, "friday": 4, "fri": 4, "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

_UNITS = {"day": "days", "days": "days",
          "week": "weeks", "weeks": "weeks",
          "month": "months", "months": "months"}

_ISO_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_DMY_RE = re.compile(r"^(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{4})$")
_DMY_WORD_RE = re.compile(r"^(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\s+(\d{4})$")
_MDY_WORD_RE = re.compile(r"^([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})$")
_IN_OFFSET_RE = re.compile(r"^in\s+(\d+)\s+(day|days|week|weeks|month|months)$")
_AGO_RE = re.compile(r"^(\d+)\s+(day|days|week|weeks|month|months)\s+ago$")
_WEEKDAY_RE = re.compile(r"^(next|last|this)\s+([a-z]+)$")


def _shift_months(ref, months):
    """Shift ``ref`` by ``months`` months, clamping the day if needed."""
    month_index = ref.month - 1 + months
    year = ref.year + month_index // 12
    month = month_index % 12 + 1
    day = min(ref.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _weekday_on_or_after(ref, target):
    delta = (target - ref.weekday()) % 7
    return ref + timedelta(days=delta)


def _weekday_after(ref, target):
    delta = (target - ref.weekday()) % 7
    return ref + timedelta(days=delta if delta else 7)


def _weekday_before(ref, target):
    delta = (ref.weekday() - target) % 7
    return ref - timedelta(days=delta if delta else 7)


def _apply_offset(ref, amount, unit):
    if unit == "days":
        return ref + timedelta(days=amount)
    if unit == "weeks":
        return ref + timedelta(weeks=amount)
    return _shift_months(ref, amount)


def _validate_reference(reference):
    if reference is None:
        return date.today()
    if not isinstance(reference, date):
        raise TypeError(
            f"reference must be a datetime.date, got "
            f"{type(reference).__name__}")
    return reference


def parse_date(text, reference=None):
    """Parse ``text`` into a :class:`datetime.date`.

    ``reference`` is the date relative expressions are measured from
    (defaults to today). Raises :class:`ValueError` for empty or
    unparseable input, :class:`TypeError` for a non-string ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    ref = _validate_reference(reference)
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    if not cleaned:
        raise ValueError("date text must not be empty")

    if cleaned == "today":
        return ref
    if cleaned == "tomorrow":
        return ref + timedelta(days=1)
    if cleaned == "yesterday":
        return ref - timedelta(days=1)
    if cleaned == "next month":
        return _shift_months(ref, 1)
    if cleaned == "last month":
        return _shift_months(ref, -1)

    match = _IN_OFFSET_RE.match(cleaned)
    if match:
        amount, unit = int(match.group(1)), _UNITS[match.group(2)]
        return _apply_offset(ref, amount, unit)

    match = _AGO_RE.match(cleaned)
    if match:
        amount, unit = int(match.group(1)), _UNITS[match.group(2)]
        return _apply_offset(ref, -amount, unit)

    match = _WEEKDAY_RE.match(cleaned)
    if match:
        direction, name = match.group(1), match.group(2)
        if name not in _WEEKDAYS:
            raise ValueError(
                f"unknown weekday {name!r} in {text!r}")
        target = _WEEKDAYS[name]
        if direction == "next":
            return _weekday_after(ref, target)
        if direction == "last":
            return _weekday_before(ref, target)
        return _weekday_on_or_after(ref, target)

    match = _ISO_RE.match(cleaned)
    if match:
        year, month, day = (int(match.group(i)) for i in (1, 2, 3))
        try:
            return date(year, month, day)
        except ValueError:
            raise ValueError(f"invalid calendar date: {text!r}")

    match = _DMY_RE.match(cleaned)
    if match:
        day, month, year = (int(match.group(i)) for i in (1, 2, 3))
        try:
            return date(year, month, day)
        except ValueError:
            raise ValueError(f"invalid calendar date: {text!r}")

    match = _DMY_WORD_RE.match(cleaned)
    if match:
        day = int(match.group(1))
        month_name = match.group(2)
        year = int(match.group(3))
        if month_name not in _MONTHS:
            raise ValueError(f"unknown month {month_name!r} in {text!r}")
        try:
            return date(year, _MONTHS[month_name], day)
        except ValueError:
            raise ValueError(f"invalid calendar date: {text!r}")

    match = _MDY_WORD_RE.match(cleaned)
    if match:
        month_name = match.group(1)
        day = int(match.group(2))
        year = int(match.group(3))
        if month_name not in _MONTHS:
            raise ValueError(f"unknown month {month_name!r} in {text!r}")
        try:
            return date(year, _MONTHS[month_name], day)
        except ValueError:
            raise ValueError(f"invalid calendar date: {text!r}")

    raise ValueError(f"could not parse date: {text!r}")

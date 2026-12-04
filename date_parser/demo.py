"""Demo: parse natural-language dates relative to Friday 4 Dec 2026."""

import os
import sys
from datetime import date

# Allow running as a plain script (`python date_parser/demo.py`):
# make the repo root importable so `date_parser` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from date_parser.parser import parse_date

REFERENCE = date(2026, 12, 4)  # a Friday

EXPRESSIONS = [
    "today",
    "tomorrow",
    "yesterday",
    "in 3 days",
    "in 2 weeks",
    "in 1 month",
    "3 days ago",
    "next Friday",
    "last Monday",
    "this Wednesday",
    "next month",
    "2026-12-25",
    "25 Dec 2026",
    "Dec 25, 2026",
    "25/12/2026",
    "not a date",
]


def main():
    print(f"Reference date: {REFERENCE} ({REFERENCE.strftime('%A')})")
    print()
    for expression in EXPRESSIONS:
        try:
            result = parse_date(expression, reference=REFERENCE)
            print(f"  {expression!r:18} -> {result} "
                  f"({result.strftime('%A')})")
        except ValueError as exc:
            print(f"  {expression!r:18} -> error: {exc}")


if __name__ == "__main__":
    main()

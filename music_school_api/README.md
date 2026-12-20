# music_school_api

Flask API for a music school: group lessons by instrument and level,
with both teacher and room double-booking rejected (409), enrolments
limited by lesson capacity (409 when full), duplicate enrolments
rejected, cancellations free a place, and revenue by lesson, instrument
and teacher.

## Endpoints
- `POST /lessons` `{title, teacher, room, instrument, level?, date, start_hour, duration_hours?, capacity, price}`
- `GET /lessons?teacher=&room=&instrument=&level=&date=`, `GET /lessons/<id>`
- `POST /enrolments` `{lesson_id, student, age?, brings_instrument?}` — total = lesson price
- `GET /enrolments?lesson_id=&status=`, `GET /enrolments/<id>`, `POST /enrolments/<id>/cancel`
- `GET /revenue`

Run: `python music_school_api/demo.py` · Tests: `pytest tests/test_music_school_api.py -q`

Demo result: Piano Foundations ($40) enrols 2 students and Guitar
Basics ($35) enrols 1; a second lesson for the same teacher at an
overlapping time is rejected with 409. Total revenue $115 from
3 enrolments (2 distinct students).

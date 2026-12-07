# Driving School API

A tiny REST driving-school API built with Flask. Instructors, students
and lessons live in an in-memory store, fresh on every app start.

## Why

Scheduling lessons is a conflict problem: neither an instructor nor a
student can be in two cars at once, so overlapping slots are rejected
(409), cancelling frees the slot, and completing lessons builds each
student's progress toward being ready for the test.

## Usage

```bash
pip install flask
python driving_school_api/demo.py
```

The demo creates an instructor and a student needing 10 lessons, books a
60-minute lesson, tries an overlapping one (rejected 409), completes the
first, and prints progress. Headline output:

```
Progress: 1/10 (10.0%), ready_for_test=False
```

To run for real: `flask --app "driving_school_api.app:create_app" run`

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/instructors` | `{"name", "licence_number", "transmission": manual/automatic/both}` (duplicate licence → 409) |
| GET | `/instructors` / `/instructors/<id>` | List / fetch instructors |
| POST | `/students` | `{"name", "required_lessons": optional, default 10}` |
| GET | `/students` / `/students/<id>` | List / fetch students |
| GET | `/students/<id>/progress` | Completed/required/remaining, percent, `ready_for_test` |
| POST | `/lessons` | `{"instructor_id", "student_id", "date", "start_time": "HH:MM", "duration_minutes": 15–240}` — overlap for instructor or student → 409 |
| GET | `/lessons` | List lessons, optionally `?instructor_id=`, `?student_id=`, `?date=` |
| GET | `/lessons/<id>` | Fetch one lesson |
| POST | `/lessons/<id>/complete` | Mark a scheduled lesson completed |
| POST | `/lessons/<id>/cancel` | Cancel a scheduled lesson (frees the slot) |

Validation errors return `400` with `{"error": "..."}`; unknown ids
`404`; slot conflicts and illegal status changes `409`.

## Run tests

```bash
python -m pytest tests/test_driving_school_api.py -v
```

# Tutoring API

A tiny REST tutoring API built with Flask. Tutors and sessions live in
an in-memory store (fresh on every app start — nothing is written to
disk), so it is ideal for learning REST patterns and for testing with
Flask's test client.

## Why

Booking a lesson is a classic CRUD-plus-rules problem: validate the
inputs, charge the right amount for the time booked, reject overlapping
sessions for the same tutor, track completion and ratings, and add up
earnings from completed sessions only. This app shows the shape of it —
JSON in, JSON out, proper status codes — without a database getting in
the way.

## Usage

```bash
pip install flask
python tutoring_api/demo.py
```

The demo creates a tutor (Ayesha Khan, Math and Physics, PKR 2000/hr),
books a 60-minute Math session on 2026-12-20 at 15:00, tries to book an
overlapping 30-minute session at 15:30 (rejected with 409), books a
non-overlapping 60-minute Physics session at 17:00, completes the first
session, rates it 5, and prints the tutor's average rating and earnings.

Example output:

```
Created tutor: {'average_rating': None, 'hourly_rate': 2000, 'id': 1, 'name': 'Ayesha Khan', 'ratings_count': 0, 'subjects': ['Math', 'Physics']}
Booked session 1: {'comment': None, 'cost': 2000.0, 'date': '2026-12-20', 'duration_minutes': 60, 'id': 1, 'rating': None, 'start_time': '15:00', 'status': 'scheduled', 'student_name': 'Usman Wajid', 'subject': 'Math', 'tutor_id': 1} (cost: 2000.0)
Overlapping session at 15:30 -> 409: {'error': 'session overlaps an existing session for this tutor on 2026-12-20'}
Booked session 2: {'comment': None, 'cost': 2000.0, 'date': '2026-12-20', 'duration_minutes': 60, 'id': 2, 'rating': None, 'start_time': '17:00', 'status': 'scheduled', 'student_name': 'Hamza', 'subject': 'Physics', 'tutor_id': 1} (cost: 2000.0)
Completed session 1: status completed
Rated session 1: rating 5, comment 'Great lesson!'
Tutor average rating: 5.0 (1 rating)
Earnings: 2000.0 from 1 completed session(s)
```

To run the app for real:

```bash
flask --app "tutoring_api.app:create_app" run
```

## API

| Method | Route | Description |
| ------ | ----- | ----------- |
| POST | `/tutors` | Create a tutor: `{"name", "subjects": ["Math", ...], "hourly_rate": number > 0}` |
| GET | `/tutors` | List all tutors, optionally `?subject=X` |
| GET | `/tutors/<id>` | Fetch one tutor |
| GET | `/tutors/<id>/earnings` | `{"tutor_id", "completed_sessions", "total_earnings"}` — completed sessions only |
| POST | `/sessions` | Book a session: `{"tutor_id", "student_name", "subject", "date": "YYYY-MM-DD", "start_time": "HH:MM", "duration_minutes": int > 0}` — cost is `hourly_rate * duration_minutes / 60` |
| GET | `/sessions` | List all sessions, optionally `?tutor_id=<id>` |
| GET | `/sessions/<id>` | Fetch one session |
| POST | `/sessions/<id>/complete` | Mark a scheduled session completed |
| POST | `/sessions/<id>/cancel` | Cancel a scheduled session (frees the slot) |
| POST | `/sessions/<id>/rate` | Rate a completed session: `{"rating": 1..5, "comment": optional}` — updates the tutor's average rating |

A tutor looks like
`{"id": 1, "name": "Ayesha Khan", "subjects": ["Math", "Physics"], "hourly_rate": 2000, "average_rating": 5.0, "ratings_count": 1}`.

A session looks like
`{"id": 1, "tutor_id": 1, "student_name": "Usman Wajid", "subject": "Math", "date": "2026-12-20", "start_time": "15:00", "duration_minutes": 60, "status": "scheduled", "cost": 2000.0, "rating": null, "comment": null}`.

Validation errors return `400` with `{"error": "..."}`; unknown ids and
routes return `404`; booking a session that overlaps an existing one
for the same tutor returns `409`, as do completing/cancelling a session
that is no longer scheduled and rating a session that is not completed.

## Run tests

```bash
python -m pytest tests/test_tutoring_api.py -v
```

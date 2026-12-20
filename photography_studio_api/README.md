# photography_studio_api

Flask API for a photography studio: shoot sessions by type and location,
photographer double-booking and studio double-use both rejected (409),
a deposit percentage (25% by default) split from the balance due,
sessions that can be completed or cancelled (with invalid transitions
rejected), and revenue with deposits collected and balance still due,
by shoot type and photographer.

## Endpoints
- `POST /sessions` `{client, photographer, shoot_type, location?, date, start_hour, duration_hours?, price, deposit_percent?}`
- `GET /sessions?photographer=&shoot_type=&location=&date=&status=`, `GET /sessions/<id>`
- `POST /sessions/<id>/cancel`, `POST /sessions/<id>/complete`
- `GET /revenue`

Run: `python photography_studio_api/demo.py` · Tests: `pytest tests/test_photography_studio_api.py -q`

Demo result: an $800 outdoor wedding shoot and a $250 studio portrait,
both with Ayesha; an overlapping booking for her is rejected with 409.
Total revenue $1,050, deposits collected $262.50, balance due $787.50.

# golf_course_api

Flask API for a golf course: tee-time slots (date, start time, 9/18 holes,
green fee per player; a second slot at the same date/time returns 409),
party bookings of 1-4 players (booking an already-booked tee time returns
409, cancelling frees it), and green-fee revenue overall or per day.

## Endpoints
- `POST /tee-times` `{date, start_time, holes?, green_fee}` — 409 on date/time clash
- `GET /tee-times?date=&available=true`, `GET /tee-times/<id>`, `POST /tee-times/<id>/cancel` (cancels its booking)
- `POST /bookings` `{tee_time_id, player, party_size}` — total = green_fee x party_size
- `GET /bookings?date=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue` or `GET /revenue?date=YYYY-MM-DD` for daily revenue

Run: `python golf_course_api/demo.py` · Tests: `pytest tests/test_golf_course_api.py -q`

Demo result: a party of 4 ($180) and a party of 2 ($90) book the 08:00 and
08:10 tee times on 2026-12-26; a second booking on 08:00 gets 409. Daily
revenue for 2026-12-26 is $270 from 6 players.

# observatory_api

Flask API for an observatory: telescopes (aperture, mount), night viewing
slots per telescope with time-clash detection (409), slot reservations
with capacity and duplicate-visitor checks (409), weather cancellation
that cancels a slot and all its reservations, and revenue totals.

## Endpoints
- `POST /telescopes` `{name, aperture_mm, mount?}` — 409 on duplicate name
- `GET /telescopes`, `GET /telescopes/<id>`
- `POST /slots` `{telescope_id, date, start_hour, hours?, capacity?, target?, price?}` — 404 unknown telescope, 409 on clash
- `GET /slots?date=&telescope_id=`, `GET /slots/<id>`
- `POST /slots/<id>/weather-cancel` `{reason?}` — cancels slot + its reservations
- `POST /reservations` `{slot_id, visitor, people?}`
- `GET /reservations?slot_id=`, `GET /reservations/<id>`, `POST /reservations/<id>/cancel`
- `GET /revenue`

Run: `python -m observatory_api.demo` · Tests: `pytest tests/test_observatory_api.py -q`

Demo result: a 400mm Main Reflector gets a 20:00–22:00 Saturn slot
(capacity 12), an overlapping slot is rejected with 409, 3 people reserve
for $45, then a weather-cancel (cloud cover) cancels the slot and the
reservation, dropping revenue back to $0.

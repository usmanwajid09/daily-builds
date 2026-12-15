# bowling_alley_api

Flask API for a bowling alley: lanes, time-slot bookings (one hour per game,
overlaps return 409), shoe rental, per-game pricing ($6/player/game,
$3.50/pair of shoes), cancellations, and a revenue summary.

## Endpoints
- `POST /lanes` `{number, lane_type?}` — 409 on duplicate number
- `GET /lanes`, `GET /lanes/<id>`
- `POST /bookings` `{lane_id, customer, date, start_hour, games, players, shoe_rentals?}`
- `GET /bookings?date=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_bowling_alley_api.py -q`

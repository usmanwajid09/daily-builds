# axe_throwing_api

Flask API for axe throwing: lanes, bookings ($20/player/hour, 1-6 players
per lane, overlapping slots return 409), throw-by-throw scoring (rings
0-6 plus 8 for a killshot, rounds of 5 throws), a per-booking scoreboard
and an all-time leaderboard with bullseye/killshot counts, cancellations,
and revenue.

## Endpoints
- `POST /lanes` `{number}` — 409 on duplicate number
- `GET /lanes`, `GET /lanes/<id>`
- `POST /bookings` `{lane_id, customer, date, start_hour, hours?, players}`
- `GET /bookings?date=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `POST /bookings/<id>/throws` `{player, score}` — score in 0,1,2,3,4,5,6,8
- `GET /bookings/<id>/scoreboard`, `GET /leaderboard`, `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_axe_throwing_api.py -q`

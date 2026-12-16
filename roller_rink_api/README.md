# roller_rink_api

Flask API for a roller rink: timed sessions (overlaps return 409) with
capacity and spots-left tracking, skate inventory by EU size, bookings
($10 ticket, $5 skate rental; over-capacity sessions and out-of-stock
sizes return 409, per session), cancellations that free spots and skates,
and a ticket/rental revenue breakdown.

## Endpoints
- `POST /sessions` `{date, start_hour, hours?, capacity, theme?}` — 409 on overlap
- `GET /sessions?date=`, `GET /sessions/<id>`, `POST /sessions/<id>/cancel`
- `POST /skates` `{size, stock}` (adds to stock), `GET /skates`
- `POST /bookings` `{session_id, customer, tickets, skate_rentals?, skate_size?}`
- `GET /bookings?session_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_roller_rink_api.py -q`

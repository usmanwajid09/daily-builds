# paintball_api

Flask API for a paintball venue: fields with capacity and hourly price,
bookings (overlapping slots and over-capacity groups return 409),
equipment rental pricing ($15/player for marker/mask/suit), paintball
packs ($10 per 500), cancellations, and a revenue breakdown.

## Endpoints
- `POST /fields` `{name, capacity, price_per_hour?}` — 409 on duplicate name
- `GET /fields`, `GET /fields/<id>`
- `POST /bookings` `{field_id, customer, date, start_hour, hours?, players, equipment_rentals?, paintball_packs?}`
- `GET /bookings?date=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_paintball_api.py -q`

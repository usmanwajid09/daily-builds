# trampoline_park_api

Flask API for a trampoline park: hourly jump slots with capacity (booking
past capacity = 409), grip-sock add-on ($2.50/pair, $12/jumper), party
bookings (10+ jumpers, 15% off tickets), cancellations that free capacity,
and a revenue summary.

## Endpoints
- `POST /slots` `{date, start_hour, capacity}` — 409 on duplicate slot
- `GET /slots?date=`, `GET /slots/<id>` (includes booked/remaining)
- `POST /bookings` / `POST /party-bookings` `{slot_id, customer, jumpers, grip_socks?}`
- `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python demo.py` · Tests: `pytest tests/test_trampoline_park_api.py -q`

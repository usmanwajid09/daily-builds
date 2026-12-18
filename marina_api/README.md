# marina_api

Flask API for a marina: berths with a maximum boat length and price per
night, mooring bookings priced by nights (a boat longer than the berth
returns 400, overlapping a confirmed booking returns 409, back-to-back
stays are fine), cancellations that free the berth, and revenue per berth.

## Endpoints
- `POST /berths` `{code, max_length_m, price_per_night, pontoon?}` — 409 on duplicate code
- `GET /berths?min_length_m=`, `GET /berths/<id>`
- `POST /bookings` `{berth_id, boat_name, boat_length_m, owner?, check_in, check_out}` — total = nights x price
- `GET /bookings?berth_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python marina_api/demo.py` · Tests: `pytest tests/test_marina_api.py -q`

Demo result: Sea Lark (10.5m) moors 4 nights in A12 ($160) and Puffin 2
nights in B03 ($50); a 15m yacht in the 8m berth gets 400 and an overlapping
booking gets 409. Total revenue $210 over 6 nights.

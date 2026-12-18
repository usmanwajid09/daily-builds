# campsite_api

Flask API for a campsite: pitches with guest capacity and price per night,
date-range bookings (overlapping a confirmed booking on the same pitch
returns 409, back-to-back stays are fine, guests over capacity returns 409),
cancellations that free the pitch, and revenue with nights sold per pitch.

## Endpoints
- `POST /pitches` `{name, capacity, price_per_night, electric_hookup?}` — 409 on duplicate name
- `GET /pitches?min_capacity=`, `GET /pitches/<id>`
- `POST /bookings` `{pitch_id, guest, check_in, check_out, guests?}` — total = nights x price
- `GET /bookings?pitch_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python campsite_api/demo.py` · Tests: `pytest tests/test_campsite_api.py -q`

Demo result: Lakeside 1 ($35/night) booked 3 nights ($105) and Woodland 2
($25/night) booked 2 nights ($50); an overlapping stay is rejected with 409.
Total revenue $155 over 5 nights.

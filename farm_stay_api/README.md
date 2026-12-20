# farm_stay_api

Flask API for farm-stay cottages: cottages booked by the night with
check-in/check-out dates, overlapping stays on the same cottage rejected
(409) while back-to-back stays are fine, guest capacity and pet rules
enforced, optional breakfast at $10 per guest per night, cancellations
free the dates, and revenue split into lodging and breakfast by cottage
and farm.

## Endpoints
- `POST /cottages` `{name, farm, capacity, bedrooms?, price_per_night, pets_allowed?}`
- `GET /cottages?farm=&pets_allowed=&min_capacity=`, `GET /cottages/<id>`
- `POST /bookings` `{cottage_id, guest, check_in, check_out, guests?, breakfast?, brings_pet?}` — total = nights x price + breakfast
- `GET /bookings?cottage_id=&status=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python farm_stay_api/demo.py` · Tests: `pytest tests/test_farm_stay_api.py -q`

Demo result: Orchard Cottage ($120/night) booked 3 nights for 2 guests
with breakfast ($420) and Barn Loft ($90/night) booked 2 nights ($180);
an overlapping stay is rejected with 409. Total revenue $600 over
5 nights sold.

# botanical_garden_api

Flask API for a botanical garden: plant collections with capacity
(overfilling returns 409), plants by species/count, guided tours with
guide time-clash detection (409) and spot capacity, tour bookings that
reject overfull tours (409), cancellations that free spots, and revenue.

## Endpoints
- `POST /collections` `{name, zone?, capacity_plants}` — 409 on duplicate name
- `GET /collections?zone=`, `GET /collections/<id>`
- `POST /plants` `{species, common_name?, collection_id, count?}` — 404 unknown collection, 409 over capacity
- `GET /plants?collection_id=`, `GET /plants/<id>`
- `POST /tours` `{title, guide, date, start_hour, duration_hours?, capacity, price?}` — 409 on guide clash
- `GET /tours?date=`, `GET /tours/<id>`, `POST /tours/<id>/cancel` (cancels its bookings)
- `POST /bookings` `{tour_id, visitor, spots}`
- `GET /bookings?tour_id=`, `GET /bookings/<id>`, `POST /bookings/<id>/cancel`
- `GET /revenue`

Run: `python -m botanical_garden_api.demo` · Tests: `pytest tests/test_botanical_garden_api.py -q`

Demo result: Rose Garden holds 120/500 Damask roses, a 10:00 Rose Walk
tour (capacity 20) is created, an overlapping tour for the same guide is
rejected with 409, 3 spots booked for $24, a 50-spot booking rejected
with 409.

# diving_school_api

Flask diving school API: courses and guided dives with depth limits,
bookings gated by certification level *and* the diver's legal depth
limit, gear rental from finite stock, and a revenue summary.

Certification ladder (depth limit): `none` 12 m, `open_water` 18 m,
`advanced` 30 m, `rescue`/`divemaster`/`instructor` 40 m. No activity
may exceed 40 m. A booking must meet the activity's
`required_certification` and its `max_depth_m` must be within the
diver's depth limit — both failures are `409`.

## Endpoints

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/courses` | `{name, max_depth_m, price, capacity?, required_certification?}` → 201; duplicate name 409 |
| GET | `/courses`, `/courses/<id>` | includes `booked` / `spots_left` |
| POST | `/dives` | `{site, date, max_depth_m, price, capacity?, required_certification?}` → 201 |
| GET | `/dives`, `/dives/<id>` | includes `booked` / `spots_left` |
| POST | `/gear` | `{name, rental_price, stock?}` → 201; duplicate name 409 |
| GET | `/gear`, `/gear/<id>` | rental stock |
| POST | `/bookings` | `{customer, certification?, course_id XOR dive_id, gear?: [{gear_id, quantity?}]}` → 201 |
| GET | `/bookings`, `/bookings/<id>` | list / one booking |
| POST | `/bookings/<id>/cancel` | returns gear; cancelling twice → 409 |
| GET | `/summary` | revenue split (activity vs gear), bookings, stock |

Validation failures return `400 {"error": ...}`, unknown ids/routes
JSON `404`, and conflicts `409`: full activity, insufficient
certification or depth rating, gear shortage (checked in full before
any stock moves), duplicate booking, double cancellation.

## Demo

```bash
python diving_school_api/demo.py
```

## Tests

```bash
python -m pytest tests/test_diving_school_api.py -q
```
